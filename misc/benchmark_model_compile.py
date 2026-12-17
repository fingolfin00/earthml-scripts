"""B6b: full SmaAt UNet synthetic training benchmark, isolated process per mode."""
from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODEL_KWARGS = dict(
    loss='MSELoss', learning_rate=1e-3, weight_decay=1e-2,
    norm='BatchNorm2d', supervised=True, n_channels=1, n_classes=1,
    longitude_padding='replicate', kernels_per_layer=2,
    conv_kernel_size=7, cbam_kernel_size=7, bilinear=True,
    reduction_ratio=16, base_channels=64, depth=5,
    use_cbam=True, use_unet_skip_connections=True,
)
MODES = ('reference', 'compile_default', 'compile_no_layout', 'compile_max_autotune', 'reference_repeat', 'reference_fp32', 'compile_fp32',
         'compile_eager', 'compile_aot_eager', 'reference_fp16', 'compile_fp16')


def precision_for(mode):
    return 'fp32' if mode.endswith('_fp32') else 'fp16' if mode.endswith('_fp16') else 'bf16'


def reference_for(mode):
    return {'fp32': 'reference_fp32', 'fp16': 'reference_fp16', 'bf16': 'reference'}[precision_for(mode)]


REFERENCES = ('reference', 'reference_fp32', 'reference_fp16')


def tensor_info(t):
    import torch
    if t is None:
        return dict(present=False)
    t = t.detach().float()
    return dict(present=True, shape=list(t.shape), elements=t.numel(),
                nan=int(torch.isnan(t).sum()), inf=int(torch.isinf(t).sum()))


def compare(a, b):
    import torch
    info = dict(actual=tensor_info(a), reference=tensor_info(b), relative_l2=None)
    if a is None or b is None:
        info['status'] = 'both_missing' if a is None and b is None else 'missing_mismatch'
    elif a.shape != b.shape:
        info['status'] = 'shape_mismatch'
    elif any(info[k][v] for k in ('actual','reference') for v in ('nan','inf')):
        info['status'] = 'nonfinite'
    else:
        d = (a.double()-b.double()).square().sum().item()
        r = b.double().square().sum().item()
        info.update(status='ok', relative_l2=math.sqrt(d/max(r,1e-30)), error2=d, reference2=r)
    return info


def finite_snapshot(snapshot):
    tensors = {'output':snapshot['output'], 'loss':snapshot['loss'], **snapshot['gradients']}
    return {k:tensor_info(v) for k,v in tensors.items()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def worker(args):
    import torch
    from earthml import build_net
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.suppress_errors = False
    mode = args.worker
    out = args.run_dir
    model = build_net(name='SmaAt_UNet', **MODEL_KWARGS).cuda().train()
    params = dict(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=MODEL_KWARGS['learning_rate'],
                            weight_decay=MODEL_KWARGS['weight_decay'])
    # Fixed synthetic batch reused by every mode; no DataLoader or transfers in timings.
    x = torch.randn(args.batch, 1, args.height, args.width, device='cuda')
    target = torch.randn_like(x)
    precision = precision_for(mode)
    fp32 = precision == 'fp32'
    fp16 = precision == 'fp16'
    amp_dtype = torch.float16 if fp16 else torch.bfloat16
    scaler = torch.amp.GradScaler('cuda', enabled=fp16, init_scale=args.fp16_init_scale)
    backend = {'compile_eager': 'eager', 'compile_aot_eager': 'aot_eager'}.get(mode, 'inductor') if mode.startswith('compile_') else None
    if fp32:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
    is_reference = mode in REFERENCES
    ref_mode = reference_for(mode)
    fn = model
    if mode.startswith('compile_'):
        options = {}
        if mode in ('compile_no_layout', 'compile_max_autotune'):
            options['layout_optimization'] = False
        if mode == 'compile_max_autotune':
            options['max_autotune'] = True
        compile_kwargs = dict(backend=backend, fullgraph=True, dynamic=False)
        if backend == 'inductor':
            compile_kwargs['options'] = options
        fn = torch.compile(model, **compile_kwargs)
    result = dict(mode=mode, status='ok', torch=str(torch.__version__),
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  gpu=torch.cuda.get_device_name(0), precision=precision, backend=backend or 'uncompiled', parameters=sum(p.numel() for p in params.values()))
    acc = args.accumulate_grad_batches
    def forward():
        with torch.autocast('cuda', dtype=amp_dtype, enabled=not fp32):
            pred = fn(x)
            loss = torch.nn.functional.mse_loss(pred, target)
        return pred, loss

    def step(i):
        a, b, c, d = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        a.record()
        pred, loss = forward()
        b.record()
        scaler.scale(loss / acc).backward()
        c.record()
        update = (i+1) % acc == 0
        old_scale = scaler.get_scale() if fp16 and update else None
        if update:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        d.record()
        d.synchronize()
        skipped = bool(fp16 and update and scaler.get_scale() < old_scale)
        return dict(optimizer_skipped=skipped, forward_ms=a.elapsed_time(b), backward_ms=b.elapsed_time(c),
                    optimizer_ms=c.elapsed_time(d) if update else 0.,
                    total_ms=a.elapsed_time(d), optimizer_step=update)

    # First training forward/backward also provides an identical-state numerical check.
    # Keep reference tensors on CPU and outside the steady-state timing interval.
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    pred, loss = forward()
    torch.cuda.synchronize()
    result['first_forward_s'] = time.perf_counter()-t
    t = time.perf_counter()
    scaler.scale(loss / acc).backward()
    torch.cuda.synchronize()
    result['first_backward_s'] = time.perf_counter()-t
    result['first_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
    result['first_peak_reserved_gib'] = torch.cuda.max_memory_reserved()/2**30
    snapshot = dict(output=pred.detach().cpu(), loss=loss.detach().cpu(),
                    gradients={k: (p.grad.detach().cpu() / scaler.get_scale() if fp16 else p.grad.detach().cpu()) if p.grad is not None else None
                               for k,p in params.items()})
    result['diagnostic_loss_scale'] = scaler.get_scale() if fp16 else None
    del pred, loss
    ref_path = out/f'{ref_mode}_tensors.pt'
    health = finite_snapshot(snapshot)
    write_json(out/f'{mode}_tensor_health.json', health)
    result['nonfinite_gradients'] = sum(bool(v.get('nan',0) or v.get('inf',0)) for k,v in health.items() if k not in ('output','loss'))
    result['missing_gradients'] = sum(not v['present'] for k,v in health.items() if k not in ('output','loss'))
    if is_reference:
        torch.save(snapshot, ref_path)
        result['numerics_pass'] = all(not (v.get('nan',0) or v.get('inf',0)) for v in health.values())
    else:
        ref = torch.load(ref_path, map_location='cpu', weights_only=True)
        checks = {k:compare(snapshot[k], ref[k]) for k in ('output','loss')}
        grads = {k:compare(g, ref['gradients'][k]) for k,g in snapshot['gradients'].items()}
        valid = all(v['status'] in ('ok','both_missing') for v in grads.values())
        good = [v for v in grads.values() if v['status']=='ok']
        partial = math.sqrt(sum(v['error2'] for v in good)/max(sum(v['reference2'] for v in good),1e-30)) if good else None
        errors = {k:v['relative_l2'] for k,v in checks.items()}
        errors['gradients'] = partial if valid else None
        result['finite_subset_gradient_relative_l2'] = partial
        result['numerical_errors'] = errors
        result['numerics_pass'] = valid and all(v is not None and v <= args.relative_l2_tolerance for v in errors.values())
        write_json(out/f'{mode}_gradients.json', grads)
        write_json(out/f'{mode}_output_checks.json', checks)
        del ref
    result['status'] = 'ok' if result['numerics_pass'] else 'numerical_failure'
    write_json(out/f'{mode}.json', result)
    del snapshot
    # Discard diagnostic gradients. All modes have executed the same first BN update.
    opt.zero_grad(set_to_none=True)
    warmup_skips = sum(step(i)['optimizer_skipped'] for i in range(args.warmup))
    result['warmup_skipped_optimizer_steps'] = warmup_skips
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    t = time.perf_counter()
    for i in range(args.repeats):
        rows.append(dict(batch=i+1, **step(i)))
    elapsed = time.perf_counter()-t
    result['final_parameters_finite'] = all(torch.isfinite(p).all().item() for p in params.values())
    if not result['final_parameters_finite']:
        result['status'] = 'numerical_failure'
        result['numerics_pass'] = False
    result['timing_complete'] = True
    result.update(wall_s=elapsed, samples_per_s=args.batch*args.repeats/elapsed,
                  median_batch_ms=statistics.median(r['total_ms'] for r in rows),
                  mean_forward_ms=statistics.mean(r['forward_ms'] for r in rows),
                  mean_backward_ms=statistics.mean(r['backward_ms'] for r in rows),
                  mean_optimizer_ms=statistics.mean(r['optimizer_ms'] for r in rows if r['optimizer_step']),
                  optimizer_steps=sum(r['optimizer_step'] and not r['optimizer_skipped'] for r in rows),
                  attempted_optimizer_steps=sum(r['optimizer_step'] for r in rows),
                  skipped_optimizer_steps=sum(r['optimizer_skipped'] for r in rows),
                  final_loss_scale=scaler.get_scale() if fp16 else None,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    if result['skipped_optimizer_steps']:
        result['status'] = 'numerical_failure'
        result['numerics_pass'] = False
    with (out/f'{mode}_batches.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/f'{mode}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name,default in [('batch',16),('height',250),('width',701),('warmup',6),('repeats',20),('seed',42),('accumulate-grad-batches',2)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES[:3]))
    p.add_argument('--fp16-init-scale', type=float, default=1024.0)
    p.add_argument('--relative-l2-tolerance', type=float, default=.03)
    p.add_argument('--output', type=Path, default=Path('../profiling/B6b_model_compile'))
    p.add_argument('--worker', choices=MODES, help=argparse.SUPPRESS)
    p.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.batch,args.height,args.width,args.warmup,args.repeats,args.accumulate_grad_batches)<1:
        p.error('Dimensions and iteration counts must be positive')
    if args.warmup % args.accumulate_grad_batches or args.repeats % args.accumulate_grad_batches:
        p.error('Warmup and repeats must be divisible by accumulation count')
    if not math.isfinite(args.fp16_init_scale) or args.fp16_init_scale <= 0:
        p.error('FP16 initial scale must be finite and positive')
    if args.relative_l2_tolerance <= 0:
        p.error('Tolerance must be positive')
    if args.worker:
        worker(args); return
    for mode in args.modes:
        if reference_for(mode) not in args.modes:
            p.error(f'Include {reference_for(mode)} for {mode} comparison')
    out = (args.output/f"job{os.environ.get('LSB_JOBID','local')}_{datetime.now():%Y%m%dT%H%M%S_%f}").resolve()
    out.mkdir(parents=True, exist_ok=False)
    meta = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    meta.update(model=MODEL_KWARGS, cpu_slots=os.environ.get('LSB_DJOB_NUMPROC'),
                environment={k:os.environ.get(k) for k in ('CC','CXX','CUDA_HOME','TRITON_PTXAS_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR')})
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('Output:',out,flush=True)
    modes = [m for m in REFERENCES if m in args.modes]+[m for m in dict.fromkeys(args.modes) if m not in REFERENCES]
    rows=[]
    for mode in modes:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',mode,'--run-dir',str(out)]
        for key in ('batch','height','width','warmup','repeats','seed','accumulate_grad_batches','relative_l2_tolerance','fp16_init_scale'):
            cmd += ['--'+key.replace('_','-'),str(getattr(args,key))]
        env=os.environ.copy()
        env.setdefault('TORCHINDUCTOR_COMPILE_THREADS','4')
        # Separate compiler caches as well as CUDA allocator state.
        for key in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):
            if env.get(key):
                env[key]=str(Path(env[key])/mode)
                Path(env[key]).mkdir(parents=True,exist_ok=True)
        print('\n===',mode,'===',flush=True)
        rc=subprocess.run(cmd,env=env).returncode
        path=out/f'{mode}.json'
        row=json.loads(path.read_text()) if path.exists() else dict(mode=mode,status='failed')
        row['exit_code']=rc
        if rc != 0:
            row['status']='failed'
        row['timing_complete']='samples_per_s' in row
        rows.append(row)
        for r in rows:
            ref_mode=reference_for(r['mode'])
            ref=next((v.get('samples_per_s') for v in rows if v['mode']==ref_mode),None)
            r['speedup_vs_reference']=r['samples_per_s']/ref if ref and r.get('samples_per_s') else None
        (out/'summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        fields=list(dict.fromkeys(k for r in rows for k in r if k!='numerical_errors'))
        with (out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
        # Keep independent modes running even if one comparison fails.
    print(json.dumps(rows,indent=2),flush=True)
    # Keep the large reference tensors only until all comparisons are complete.
    for name in REFERENCES:
        (out/f'{name}_tensors.pt').unlink(missing_ok=True)
    if any(r['status']!='ok' or not r.get('numerics_pass',False) for r in rows) or len(rows)!=len(modes):
        raise SystemExit(1)


if __name__=='__main__':
    main()
