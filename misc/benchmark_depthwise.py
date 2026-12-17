"""B6a: compiled and eager isolated depthwise convolution benchmark for EarthML SmaAt_UNet."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Match the B4 architecture. The discovery pass uses batch=1; timings use 16.
MODEL_KWARGS = dict(
    loss="MSELoss", learning_rate=1e-3, weight_decay=0.0,
    norm="BatchNorm2d", supervised=True, n_channels=1, n_classes=1,
    longitude_padding="replicate", kernels_per_layer=2,
    conv_kernel_size=7, cbam_kernel_size=7, bilinear=True,
    reduction_ratio=16, base_channels=64, depth=5,
    use_cbam=True, use_unet_skip_connections=True,
)
# label, precision, channels_last, cudnn_enabled, cudnn_benchmark, split_multiplier
MODES = [
    ("reference", "bf16", False, True, True, False),
    ("bf16_no_benchmark", "bf16", False, True, False, False),
    ("bf16_native", "bf16", False, False, False, False),
    ("fp16", "fp16", False, True, True, False),
    ("fp32_tf32", "fp32", False, True, True, False),
    ("bf16_split_multiplier", "bf16", False, True, True, True),
    ("bf16_channels_last", "bf16", True, True, True, False),
    ("compile_default", "bf16", False, True, True, False),
    ("compile_max_autotune", "bf16", False, True, True, False),
]


def discover(args):
    from earthml import build_net
    model = build_net(name="SmaAt_UNet", **MODEL_KWARGS).cuda().eval()
    layers = []
    handles = []
    def hook(name):
        def record(m, inputs):
            x = inputs[0]
            layers.append(dict(name=name, shape=[args.batch, *x.shape[1:]],
                out_channels=m.out_channels, groups=m.groups,
                kernel=list(m.kernel_size), stride=list(m.stride),
                padding=list(m.padding), dilation=list(m.dilation),
                bias=m.bias is not None, input_dtype=str(x.dtype).split('.')[-1]))
        return record
    for name, m in model.named_modules():
        # Match the depthwise member, not the CBAM or pointwise convolution.
        if isinstance(m, nn.Conv2d) and ".depthwise." in name and m.groups == m.in_channels:
            handles.append(m.register_forward_pre_hook(hook(name)))
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(torch.randn(1, MODEL_KWARGS['n_channels'], args.height, args.width, device="cuda"))
        torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()
    if not layers:
        raise RuntimeError("No depthwise convolutions found; inspect model.named_modules().")
    return layers


def conv_fn(x, w, b, spec, split):
    kw = dict(stride=spec['stride'], padding=spec['padding'], dilation=spec['dilation'], groups=spec['groups'])
    if not split:
        return F.conv2d(x, w, b, **kw)
    # Output channels are ordered [c0*m0,c0*m1,c1*m0,c1*m1,...].
    # Splitting by multiplier preserves this order and the original weights.
    c = spec['groups']
    mult = w.shape[0] // c
    ws = w.reshape(c, mult, *w.shape[1:])
    bs = None if b is None else b.reshape(c, mult)
    ys = [F.conv2d(x, ws[:, j].contiguous(), None if bs is None else bs[:, j].contiguous(), **kw)
          for j in range(mult)]
    return torch.stack(ys, dim=2).flatten(1, 2)


def signature(s):
    return json.dumps({k:v for k,v in s.items() if k != 'name'}, sort_keys=True)


def bench(spec, mode, args):
    label, precision, cl, cudnn, autotune, split = mode
    torch.backends.cudnn.enabled = cudnn
    torch.backends.cudnn.benchmark = autotune
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    fmt = torch.channels_last if cl else torch.contiguous_format
    dtype = {'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[precision]
    # Same seed and FP32 master parameters for all modes. Match incoming activation
    # precision: first-layer input is FP32, internal activations usually low precision.
    torch.manual_seed(args.seed)
    xdtype = torch.float32 if precision == 'fp32' or spec['input_dtype'] == 'float32' else dtype
    x = torch.randn(spec['shape'], device='cuda', dtype=torch.float32).to(dtype=xdtype, memory_format=fmt).requires_grad_()
    w = (torch.randn(spec['out_channels'], 1, *spec['kernel'], device='cuda') * .02).to(memory_format=fmt).requires_grad_()
    b = torch.zeros(spec['out_channels'], device='cuda', requires_grad=True) if spec['bias'] else None
    params = (x,w) if b is None else (x,w,b)
    def eager(x, w, b):
        with torch.autocast('cuda', dtype=dtype, enabled=precision != 'fp32'):
            return conv_fn(x,w,b,spec,split)
    compiled = label.startswith('compile_')
    fn = eager
    if compiled:
        # Each unique shape is a separate experiment, not a recompilation stress test.
        torch._dynamo.reset()
        fn = torch.compile(eager, backend='inductor', fullgraph=True, dynamic=False,
                           mode='default' if label == 'compile_default' else 'max-autotune-no-cudagraphs')
    def forward():
        return fn(x, w, b)
    # Generate the same upstream gradient from eager output in every mode.
    y_ref = eager(x, w, b)
    grad = torch.randn_like(y_ref)
    g_ref = torch.autograd.grad(y_ref, params, grad) if compiled else None
    if not compiled:
        del y_ref
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = forward()
    torch.cuda.synchronize()
    first_forward_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    g = torch.autograd.grad(y, params, grad)
    torch.cuda.synchronize()
    first_backward_s = time.perf_counter() - t0
    diagnostics = {}
    if compiled:
        # Chunk reductions to avoid large FP32 temporary tensors for decoder layers.
        def compare(a, ref):
            a, ref = a.detach().reshape(-1), ref.detach().reshape(-1)
            error2 = scale2 = 0.0
            finite = True
            for i in range(0, a.numel(), 1_000_000):
                v = a[i:i+1_000_000].float()
                r = ref[i:i+1_000_000].float()
                error2 += (v-r).square().sum().item()
                scale2 += r.square().sum().item()
                finite &= bool(torch.isfinite(v).all().item() and torch.isfinite(r).all().item())
            return (error2/max(scale2, 1e-30))**0.5, finite
        checks = [compare(y,y_ref)] + [compare(a,r) for a,r in zip(g,g_ref)]
        for name, (err, finite) in zip(['output','input_grad','weight_grad','bias_grad'],checks):
            diagnostics[name+'_relative_l2'] = err
            diagnostics[name+'_finite'] = finite
        # Diagnostic gate, not a proof of equivalent model convergence.
        diagnostics['numerics_pass'] = all(finite and err <= args.relative_l2_tolerance for err,finite in checks)
        del y_ref,g_ref
    del y,g
    for _ in range(args.warmup):
        y = forward()
        g = torch.autograd.grad(y, params, grad)
        del y,g
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fw, bw, total = [], [], []
    for _ in range(args.repeats):
        a, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        y = forward()
        mid.record()
        g = torch.autograd.grad(y, params, grad)
        end.record(); end.synchronize()
        fw.append(a.elapsed_time(mid)); bw.append(mid.elapsed_time(end)); total.append(a.elapsed_time(end))
        del y,g
    return dict(first_forward_s=first_forward_s, first_backward_s=first_backward_s, **diagnostics, forward_ms=statistics.median(fw), backward_ms=statistics.median(bw),
                total_ms=statistics.median(total), min_total_ms=min(total),
                max_total_ms=max(total), peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def check_split():
    # Verify mathematical equivalence independently in FP64 on CPU.
    x = torch.randn(2,3,11,13,dtype=torch.float64,requires_grad=True)
    w = torch.randn(6,1,7,7,dtype=torch.float64,requires_grad=True)
    b = torch.randn(6,dtype=torch.float64,requires_grad=True)
    spec = dict(groups=3,stride=[1,1],padding=[0,0],dilation=[1,1])
    y = conv_fn(x,w,b,spec,False); z = conv_fn(x,w,b,spec,True)
    torch.testing.assert_close(y,z)
    grad = torch.randn_like(y)
    for a,c in zip(torch.autograd.grad(y,(x,w,b),grad), torch.autograd.grad(z,(x,w,b),grad)):
        torch.testing.assert_close(a,c)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--height',type=int,default=250)
    p.add_argument('--width',type=int,default=701)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=Path('../profiling/B6a_compile'))
    p.add_argument('--modes',nargs='+',choices=[m[0] for m in MODES],default=['reference','compile_default'])
    p.add_argument('--shape-ids',type=int,nargs='+',default=None,help='Benchmark selected zero-based unique shape IDs')
    p.add_argument('--relative-l2-tolerance',type=float,default=0.03)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '4')
    check_split()
    if args.self_test:
        print('Split multiplier forward and gradient equivalence: PASS'); return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU required for B6a.')
    if min(args.batch,args.height,args.width,args.warmup,args.repeats)<1:
        p.error('Dimensions, warmup and repeats must be positive.')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=False
    stamp=datetime.now().strftime('%Y%m%dT%H%M%S_%f')
    output=args.output / f"job{os.environ.get('LSB_JOBID','local')}_{stamp}"
    output.mkdir(parents=True,exist_ok=False)
    layers=discover(args)
    counts=Counter(signature(s) for s in layers)
    unique={signature(s):s for s in layers}
    specs=list(unique.values())
    if args.shape_ids is not None and (not args.shape_ids or min(args.shape_ids)<0 or max(args.shape_ids)>=len(specs)):
        p.error('Invalid shape ID')
    selected_specs=[(i,s) for i,s in enumerate(specs) if args.shape_ids is None or i in args.shape_ids]
    torch.cuda.empty_cache()
    meta=dict(torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
              gpu=torch.cuda.get_device_name(),cpu_slots=os.environ.get('LSB_DJOB_NUMPROC'),
              model=MODEL_KWARGS,batch=args.batch,height=args.height,width=args.width,
              warmup=args.warmup,repeats=args.repeats,seed=args.seed,layers=layers,shape_ids=[i for i,_ in selected_specs],
              compile_cache=os.environ.get("TORCHINDUCTOR_CACHE_DIR"), relative_l2_tolerance=args.relative_l2_tolerance)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(f'{len(layers)} depthwise layers, {len(specs)} unique signatures; output: {output}',flush=True)
    rows=[]
    modes=[m for m in MODES if m[0] in args.modes]
    for i,s in selected_specs:
        for mode in modes:
            torch.cuda.empty_cache()
            row=dict(shape_id=i,layer=s['name'],shape=str(s['shape']),out_channels=s['out_channels'],
                     groups=s['groups'],kernel=str(s['kernel']),input_dtype=s['input_dtype'],
                     multiplicity=counts[signature(s)],mode=mode[0],status='ok',error='')
            try:
                row.update(bench(s,mode,args))
            except Exception as e:
                row.update(status='failed',error=str(e))
            finally:
                gc.collect(); torch.cuda.empty_cache()
            rows.append(row)
            print(f"[{i+1}/{len(specs)}] {s['shape']} -> {s['out_channels']} {mode[0]}: {row.get('total_ms','FAILED')}",flush=True)
            fields=list(dict.fromkeys(k for r in rows for k in r))
            with (output/'results.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    summary=[]
    for mode in modes:
        selected=[r for r in rows if r['mode']==mode[0] and r['status']=='ok' and r.get('numerics_pass',True)]
        summary.append(dict(mode=mode[0],successful_shapes=len(selected),total_shapes=len(selected_specs),
            first_call_s=sum(r['first_forward_s']+r['first_backward_s'] for r in selected),
            weighted_ms_per_batch=sum(r['total_ms']*r['multiplicity'] for r in selected) if len(selected)==len(selected_specs) else None))
    ref=next((r['weighted_ms_per_batch'] for r in summary if r['mode']=='reference'),None)
    for r in summary:
        r['speedup_vs_reference']=ref/r['weighted_ms_per_batch'] if ref and r['weighted_ms_per_batch'] else None
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
