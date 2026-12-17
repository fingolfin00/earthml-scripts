"""Read-only audit of saved NN targets against candidate analysis lead offsets.
Run with the same earthml environment used by the training scripts.
No models are loaded. Missing normalizers may be refitted per candidate. Optional reconstructed outputs
are isolated from historical stores and never treated as saved evidence.
"""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
import gc
import importlib
import inspect
import re

import numpy as np
import xarray as xr
import torch

from earthml import (
    LeadtimeUnit, Normalize, XarrayDataset, get_experiment_configs,
    make_leadtime_datasets, dataset_kwargs_from_settings,
    reconstruct_normalized_fields, diagnostics,
)

# ==========================================================
# Configuration
# ==========================================================
EXPERIMENTS_ROOT = Path.home() / "ML/training/seasonal/experiments_offset_validation"
VARIABLES = ["t2m"]  # None = all
REGIONS = ["World"]  # None = all
FILTERS = {           # e.g. dict(target_mode="anomaly_residual")
    # "target_mode": "analysis",
}
LEADTIMES = [6]      # e.g. [1, 6]; None = all
SPLITS = ("train", "val", "test")     # e.g. ("train", "val", "test")
EXTRA_OFFSETS = (0,)  # configured offset is always included
MAX_TIMES = 10        # evenly spaced initializations per store; None = all
TIMES_PER_BATCH = 1   # limit tensor memory; increase if desired
ATOL = 1e-4           # normalized units, not Kelvin
RTOL = 1e-5
INTERPOLATE_ANALYSIS = None  # None: infer from run log, then monthly/yearly convention
CHECK_INPUT = True    # corroborating check; not the criterion for target match
NORMALIZED_SOURCE = "saved"  # saved / reconstructed / auto (saved preferred)
ALLOW_NORMALIZER_REFIT = True
SAVE_REFITTED_NORMALIZERS = False  # candidate-specific files only
SAVE_RECONSTRUCTED_FIELDS = False  # optional, separate candidate stores
LOG_RTOL = 1e-3
LOG_ATOL = 1e-7
RECONSTRUCTION_TIMES_PER_BATCH = 4  # full split for comparison with historical log
LOG_METRIC_MODE = "streaming"  # streaming / full; full calls diagnostics once on entire split

PRE = importlib.import_module(make_leadtime_datasets.__module__)
# Import exactly the functions used by the installed diagnostics implementation.
DIAG = importlib.import_module(diagnostics.__module__)
masked_geo_mse = DIAG.masked_geo_mse
expand_mask_to = DIAG.expand_mask_to


@contextmanager
def candidate_offset(offset):
    """Adapt only the analysis selection in the old or corrected extractor.

    Old extractor: intercept its compute_valid_times call, not forecast lead.
    Corrected extractor: override its explicit lead_period_offset argument.
    Restore functions even on exceptions. Not thread safe; audit runs serially.
    """
    original = PRE.extract_period_from_ds
    signature = inspect.signature(original)
    compute = PRE.compute_valid_times
    compute_signature = inspect.signature(compute)

    def extract(*args, **kwargs):
        if 'lead_period_offset' in signature.parameters:
            bound = signature.bind(*args, **kwargs)
            bound.arguments['lead_period_offset'] = offset
            return original(*bound.args, **bound.kwargs)

        calls = 0
        def shifted(*a, **k):
            nonlocal calls
            calls += 1
            bound = compute_signature.bind(*a, **k)
            if 'lead_period_offset' in compute_signature.parameters:
                bound.arguments['lead_period_offset'] = offset
            else:
                bound.arguments['leadtime_value'] += offset
            return compute(*bound.args, **bound.kwargs)

        PRE.compute_valid_times = shifted
        try:
            result = original(*args, **kwargs)
            if calls != 1:
                raise RuntimeError(f'Unexpected valid-time call count: {calls}')
            return result
        finally:
            PRE.compute_valid_times = compute

    PRE.extract_period_from_ds = extract
    try:
        yield
    finally:
        PRE.extract_period_from_ds = original


def interpolation(s, directory, suffix):
    if INTERPOLATE_ANALYSIS is not None:
        return INTERPOLATE_ANALYSIS
    log = directory / 'logs' / f'run{suffix}.log'
    if log.exists():
        matches = re.findall(r'preprocessing\.interpolate_analysis\s*│\s*(True|False)', log.read_text(errors='replace'))
        if matches and len(set(matches)) == 1:
            return matches[0] == 'True'
        if matches:
            raise ValueError('Conflicting interpolation settings in run log')
    value = LeadtimeUnit(s.leadtime_unit).value in ('months', 'years')
    print(f'  NOTE: interpolation inferred as {value}; override if needed')
    return value


def stores_for(s, lt):
    prefix = f'exp_{lt}_{s.leadtime_unit.value}'
    for directory in sorted(s.exp_dir.glob(prefix + '*')):
        if not directory.is_dir() or not (directory.name == prefix or directory.name.startswith(prefix + '_')):
            continue
        for split in SPLITS:
            saved = {}
            physical = {}
            for path in sorted(directory.glob(f'{split}_preds*_normalized.zarr')):
                suffix = path.name.removeprefix(f'{split}_preds').removesuffix('_normalized.zarr')
                saved[suffix] = path
            for path in sorted(directory.glob(f'{split}_preds*.zarr')):
                if path.name.endswith('_normalized.zarr'):
                    continue
                suffix = path.name.removeprefix(f'{split}_preds').removesuffix('.zarr')
                physical[suffix] = path
            for suffix in sorted(set(saved) | set(physical)):
                if NORMALIZED_SOURCE != 'reconstructed' and suffix in saved:
                    yield split, saved[suffix], suffix
                elif NORMALIZED_SOURCE != 'saved' and suffix in physical:
                    yield split, physical[suffix], suffix
                else:
                    print(f'  {directory.name}/{split}{suffix}: required store unavailable')


def is_saved(path):
    return path.name.endswith('_normalized.zarr')


def historical_mse(s, path, split, suffix):
    """Use only unambiguous original diagnostic tables (test, val, train order)."""
    log = path.parent / 'logs' / f'run{suffix}.log'
    if not log.exists():
        return None
    text = log.read_text(errors='replace')
    # Match the exact table title, not the separate ML contribution table.
    sections = re.split(r'Normalized tensor diagnostics[^\n]*\n', text)[1:]
    order = ['test', 'val', 'train'] if s.split_strategy == 'explicit' else ['test', 'train']
    if len(sections) != len(order) or split not in order:
        return None
    section = sections[order.index(split)]
    mse = re.search(r'│\s*Overall\s*│\s*MSE\s*│\s*([0-9.eE+-]+)', section)
    base = re.search(r'│\s*│\s*Baseline MSE\s*│\s*([0-9.eE+-]+)', section)
    if not mse:
        return None
    # Some historical anomaly runs did not log an original-forecast baseline.
    return float(mse.group(1)), float(base.group(1)) if base else None


def diagnostic_mask(dataset):
    """Same mask selection as XarrayDataset.__getitem__, without renormalizing."""
    mx, my = dataset.x_mask, dataset.y_mask
    if dataset.torch_mask == 'target':
        return my
    if dataset.torch_mask == 'input':
        return mx
    if dataset.torch_mask == 'both':
        if dataset.channel_representation == 'init_period':
            return mx.any(dim=1, keepdim=True) & my
        return mx & my
    raise ValueError(f'Unsupported torch_mask={dataset.torch_mask}')


def diagnostic_tensors(fields, dataset):
    def tensor(name):
        a = saved_array(fields, name, 'target_channel', fields.time.values)
        return torch.from_numpy(np.ascontiguousarray(a)).float()

    pred, target, base = map(tensor, ('prediction', 'target', 'baseline'))
    mask = expand_mask_to(pred, diagnostic_mask(dataset).cpu())
    lat = torch.as_tensor(fields.latitude.values.copy(), dtype=torch.float32)
    if pred.shape != target.shape or pred.shape != base.shape:
        raise ValueError('Reconstructed diagnostic tensor shapes differ')
    return pred, target, base, mask, lat


def weighted_support(mask, lat):
    weights = torch.cos(torch.deg2rad(lat)).clamp_min(0).view(1, 1, -1, 1)
    return float((mask.to(torch.float32) * weights).sum(dtype=torch.float64))


def verify_streaming_metric():
    """Check that installed geographic MSE pools unequal masks by weight."""
    lat = torch.tensor([-80., 0., 45.])
    y = torch.zeros(3, 2, 3, 2)
    p = torch.arange(y.numel(), dtype=torch.float32).reshape_as(y) / 7
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[0, :, 1:, :] = False
    mask[1, 0, :, :] = False
    parts = [(p[:1], y[:1], mask[:1]), (p[1:], y[1:], mask[1:])]
    sums = [weighted_support(m, lat) for _, _, m in parts]
    values = [float(masked_geo_mse(a, b, m, lat)) for a, b, m in parts]
    pooled = np.dot(sums, values) / sum(sums)
    full = float(masked_geo_mse(p, y, mask, lat))
    if not np.isclose(pooled, full, rtol=1e-5, atol=1e-7):
        raise RuntimeError('Installed masked_geo_mse does not pass weighted pooling check; use LOG_METRIC_MODE="full"')


def candidate_normalizers(s, data, path, suffix, offset):
    """Preserve any original normalizer; refit missing ones only on training."""
    weights = path.parent / 'weights'
    paths = [weights / f'normalize_{kind}{suffix}.joblib' for kind in ('input', 'target')]
    if all(p.exists() for p in paths):
        return (*(Normalize.load(p) for p in paths), False)
    if not ALLOW_NORMALIZER_REFIT:
        raise FileNotFoundError(f'Missing fitted normalizers in {weights}')
    # Do not silently guess the original regional/monthly training partition.
    if s.regional_training or s.separate_training_by_init_period is not None:
        raise NotImplementedError('Refit requires original regional/monthly partition; supply saved normalizers')
    if s.normalization != 'full':
        raise NotImplementedError('Refit requires full normalization')
    from earthml import load_or_fit_normalizers
    seed = s.seed
    if suffix:
        match = re.fullmatch(r'_seed(\d+)_repeat(\d+)', suffix)
        if match is None:
            raise ValueError(f'Cannot identify historical seed from {suffix!r}')
        seed = int(match.group(1))
    cfg = dataset_kwargs_from_settings(s)
    def make(split):
        pair = data.get(split)
        if pair is None:
            return None
        if not isinstance(pair, dict):
            raise TypeError(f'Expected raw {split} pair')
        return XarrayDataset(pair['x'], pair['y'], **cfg)
    train, val = make('train'), make('val')
    if train is None:
        raise ValueError('Original training partition unavailable')
    print(f'      REFIT missing normalizer(s): candidate offset={offset}, seed={seed}; training subset only')
    nx, ny = load_or_fit_normalizers(s=s, train_dataset=train, val_dataset=val,
                                    weights_dir=weights, suffix=suffix, seed=seed,
                                    allow_refit=True)
    del train, val
    # The library refits both if either is missing; retain any historical one.
    nx = Normalize.load(paths[0]) if paths[0].exists() else nx
    ny = Normalize.load(paths[1]) if paths[1].exists() else ny
    if SAVE_REFITTED_NORMALIZERS:
        dest = path.parent / 'offset_audit' / f'offset_{offset}' / 'weights'
        dest.mkdir(parents=True, exist_ok=True)
        for original, norm in zip(paths, (nx, ny)):
            if not original.exists():
                out = dest / original.name
                if not out.exists():
                    norm.save(out)
    return nx, ny, True


def reconstruct_candidate(s, pair, data, path, suffix, split, offset):
    """Generate fields from historical physical predictions, not historical targets.

    Compare full-split candidate MSEs with independent historical log values.
    This is corroboration, not a saved-target identity test.
    """
    if s.normalization != 'full':
        raise NotImplementedError('Reconstruction requires full normalization')
    nx, ny, refitted = candidate_normalizers(s, data, path, suffix, offset)
    expected = historical_mse(s, path, split, suffix)
    cfg = dataset_kwargs_from_settings(s)
    cfg.update(sample_target_mean='input', sample_target_std='input')
    x, y = pair['x'], pair['y']
    tx, ty = x.earthml.guessed_dims.time, y.earthml.guessed_dims.time
    numerators = np.zeros(2, dtype=np.float64)
    denominator = 0.0
    full_batches = []
    latitude_ref = None
    output = (path.parent / 'offset_audit' / f'offset_{offset}' /
              f'{split}_preds{suffix}_reconstructed.zarr')
    with xr.open_zarr(path, consolidated=False) as physical:
        times = physical.time.values
        if len(times) == 0 or len(np.unique(times)) != len(times):
            raise ValueError('Empty or duplicate physical prediction times')
        if not np.isin(times, x[tx].values).all() or not np.isin(times, y[ty].values).all():
            raise ValueError('Candidate missing physical prediction timestamps')
        # Climatologies are computed for each candidate by the same preprocessing.
        def spatial(clim):
            if clim is None:
                return None
            return clim.sel({d: physical[d].values for d in ('latitude', 'longitude') if d in clim.dims})
        if SAVE_RECONSTRUCTED_FIELDS:
            if output.exists():
                raise FileExistsError(f'Candidate output already exists: {output}')
            output.parent.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(times), RECONSTRUCTION_TIMES_PER_BATCH):
            t = times[start:start + RECONSTRUCTION_TIMES_PER_BATCH]
            dataset = XarrayDataset(select_saved_grid(x, physical, tx, t),
                                    select_saved_grid(y, physical, ty, t), **cfg)
            fields = reconstruct_normalized_fields(
                s=s, dataset=dataset, physical_predictions=physical.sel(time=t),
                normalize_input=nx, normalize_target=ny,
                fc_clim=spatial(data['x_clim']), an_clim=spatial(data['y_clim']))
            fields.attrs.update(normalized_source='reconstructed',
                                candidate_lead_period_offset=int(offset),
                                historical_target_verified=False,
                                normalizers_refitted=refitted)
            pred, target, base, mask, lat = diagnostic_tensors(fields, dataset)
            if latitude_ref is None:
                latitude_ref = lat
            elif not torch.equal(latitude_ref, lat):
                raise ValueError('Latitude grid changed between batches')
            if LOG_METRIC_MODE == 'full':
                full_batches.append((pred, target, base, mask))
            else:
                den = weighted_support(mask, lat)
                if den > 0:
                    denominator += den
                    for i, value in enumerate((pred, base)):
                        mse = float(masked_geo_mse(value, target, mask, lat))
                        numerators[i] += mse * den
            del pred, target, base, mask
            if SAVE_RECONSTRUCTED_FIELDS:
                # Separate candidate directory; never replace the original normalized store.
                fields.to_zarr(output, mode='w' if start == 0 else 'a',
                               append_dim=None if start == 0 else 'time', consolidated=False,
                               zarr_format=2, safe_chunks=False)
            fields.close()
            del dataset, fields
        if LOG_METRIC_MODE == 'full':
            if not full_batches:
                raise ValueError('No diagnostic batches')
            pred, target, base, mask = [torch.cat(parts, dim=0) for parts in zip(*full_batches)]
            full_batches.clear()
            table = diagnostics(preds=pred, target=target, mask=mask,
                                latitudes=latitude_ref, baseline=base)
            actual = np.array([table['Overall']['MSE'], table['Overall']['Baseline MSE']])
            del pred, target, base, mask
        else:
            if denominator <= 0 or not np.isfinite(numerators).all():
                raise ValueError('Invalid reconstructed metric support')
            actual = numerators / denominator
    print(f'      RECONSTRUCTED full split ({len(times)} times, {LOG_METRIC_MODE}, mask={s.torch_mask}): MSE={actual[0]:.10g}, baseline MSE={actual[1]:.10g}')
    if SAVE_RECONSTRUCTED_FIELDS:
        print(f'      Saved candidate fields: {output}')
    if expected is None:
        print('      No unambiguous comparable historical diagnostic; target offset unverified')
        return None
    if expected[1] is None:
        matches = bool(np.isclose(actual[0], expected[0], rtol=LOG_RTOL, atol=LOG_ATOL))
        print(f'      Historical log: MSE={expected[0]:.10g}; {"MATCH" if matches else "DIFFERS"} (model MSE only; weaker evidence)')
    else:
        matches = bool(np.allclose(actual, expected, rtol=LOG_RTOL, atol=LOG_ATOL))
        print(f'      Historical log: MSE={expected[0]:.10g}, baseline MSE={expected[1]:.10g}; {"MATCH" if matches else "DIFFERS"}')
    return matches, None, ('model MSE only' if expected[1] is None else 'model and baseline MSE') + ('; candidate-refitted normalizers' if refitted else '; original normalizers')


class Difference:
    def __init__(self):
        self.count = self.mask_mismatch = self.outside = 0
        self.sse = self.maximum = 0.0

    def update(self, actual, expected, actual_mask, expected_mask):
        if actual.shape != expected.shape or actual_mask.shape != actual.shape or expected_mask.shape != expected.shape:
            raise ValueError(f'Tensor shape mismatch: {actual.shape} / {expected.shape}')
        self.mask_mismatch += int(np.count_nonzero(actual_mask != expected_mask))
        valid = actual_mask & expected_mask
        a, b = actual[valid].astype(np.float64), expected[valid].astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Non-finite values in valid target/input cells')
        d = np.abs(a - b)
        self.count += d.size
        self.sse += float(np.dot(d, d))
        self.maximum = max(self.maximum, float(d.max(initial=0)))
        self.outside += int(np.count_nonzero(d > ATOL + RTOL * np.abs(b)))

    @property
    def matches(self):
        return self.count > 0 and self.mask_mismatch == 0 and self.outside == 0

    def __str__(self):
        rmse = np.sqrt(self.sse / self.count) if self.count else np.nan
        return (f'{"PASS" if self.matches else "FAIL"} rmse={rmse:.8g} '
                f'max={self.maximum:.8g} outside={self.outside}/{self.count} '
                f'mask_mismatch={self.mask_mismatch}')


def select_saved_grid(da, saved, time_dim, times):
    da = da.sel({time_dim: times})
    for dim in ('latitude', 'longitude'):
        if dim not in saved.dims or dim not in da.dims:
            raise ValueError(f'Missing expected spatial dimension {dim}')
        da = da.sel({dim: saved[dim].values})
        np.testing.assert_array_equal(da[dim].values, saved[dim].values)
    return da


def saved_array(ds, name, channel, times):
    da = ds[name].sel(time=times)
    if 'sample_within_init' not in da.dims:
        da = da.expand_dims(sample_within_init=[0])
    da = da.transpose('time', 'sample_within_init', channel, 'latitude', 'longitude')
    a = da.values
    return a.reshape(-1, *a.shape[2:])


def compare_store(s, pair, data, path, suffix, offset):
    nx, ny, refitted = candidate_normalizers(s, data, path, suffix, offset)
    with xr.open_zarr(path, consolidated=False) as saved:
        if saved.attrs.get('normalized_source') == 'reconstructed':
            raise ValueError('Reconstructed store is not independent historical target evidence')
        if not {'target', 'target_mask'} <= set(saved.data_vars):
            raise ValueError('Saved target/target_mask required for independent audit')
        times = saved.time.values
        if len(times) == 0 or len(np.unique(times)) != len(times):
            raise ValueError('Empty or duplicate saved initialization timestamps')
        if MAX_TIMES is not None and len(times) > MAX_TIMES:
            times = times[np.linspace(0, len(times) - 1, MAX_TIMES, dtype=int)]
        x, y = pair['x'], pair['y']
        tx, ty = x.earthml.guessed_dims.time, y.earthml.guessed_dims.time
        missing = times[~np.isin(times, x[tx].values) | ~np.isin(times, y[ty].values)]
        if len(missing):
            raise ValueError(f'Candidate missing {len(missing)} audited initializations; first={missing[0]}')
        cfg = dataset_kwargs_from_settings(s)
        # _core_train forces input-derived target sample statistics for inference
        # on all three splits. Saved metadata takes precedence for older stores.
        for key in ('sample_target_mean', 'sample_target_std'):
            cfg[key] = saved.attrs.get(key, 'input')
        target_diff, input_diff = Difference(), Difference()
        check_input = CHECK_INPUT and {'input', 'input_mask'} <= set(saved.data_vars)
        for start in range(0, len(times), TIMES_PER_BATCH):
            t = times[start:start + TIMES_PER_BATCH]
            dataset = XarrayDataset(
                select_saved_grid(x, saved, tx, t),
                select_saved_grid(y, saved, ty, t),
                **cfg,
            )
            if dataset.samples_per_init != saved.sizes.get('sample_within_init', 1):
                raise ValueError('Samples per initialization differ')
            if 'sample_realization' in saved.coords:
                rd = dataset.input_ds.earthml.guessed_dims.realization
                if rd is None or rd not in dataset.input_ds.dims:
                    raise ValueError('Saved sample realization labels cannot be checked')
                np.testing.assert_array_equal(saved.sample_realization.values, dataset.input_ds[rd].values)
            for coord, channels in [('target_channel_name', dataset.target_channels), ('input_channel_name', dataset.input_channels)]:
                if coord in saved.coords:
                    np.testing.assert_array_equal(saved[coord].values, [c.name for c in channels])
            dataset.transform_x, dataset.transform_y = nx, ny
            with torch.no_grad():
                samples = [dataset[i] for i in range(len(dataset))]
                target = torch.stack([b[1] for b in samples]).cpu().numpy()
                target_mask = dataset.y_mask.cpu().numpy().astype(bool)
                target_diff.update(target, saved_array(saved, 'target', 'target_channel', t), target_mask,
                                   saved_array(saved, 'target_mask', 'target_channel', t).astype(bool))
                if check_input:
                    inp = torch.stack([b[0] for b in samples]).cpu().numpy()
                    mask = dataset.x_mask.cpu().numpy().astype(bool)
                    if inp.shape[1] > mask.shape[1] and dataset.pass_mask_as_input_extra_channel:
                        extra = np.ones((mask.shape[0], inp.shape[1] - mask.shape[1], *mask.shape[2:]), dtype=bool)
                        mask = np.concatenate([mask, extra], axis=1)
                    input_diff.update(inp, saved_array(saved, 'input', 'input_channel', t), mask,
                                      saved_array(saved, 'input_mask', 'input_channel', t).astype(bool))
            del samples, dataset
        return target_diff, input_diff if check_input else None, len(times), saved.sizes['time'], refitted


def audit(s):
    print(f'\n{s.output_name}\n  mode={s.target_mode}, configured offset={s.lead_period_offset}')
    leads = s.leadtimes if LEADTIMES is None else [lt for lt in LEADTIMES if lt in s.leadtimes]
    offsets = tuple(dict.fromkeys((s.lead_period_offset, *EXTRA_OFFSETS)))
    for lt in leads:
        stores = list(stores_for(s, lt))
        if not stores:
            print(f'  lead={lt}: UNVERIFIABLE (no usable per-lead stores for {SPLITS})')
            continue
        grouped = defaultdict(list)
        for split, path, suffix in stores:
            try:
                grouped[interpolation(s, path.parent, suffix)].append((split, path, suffix))
            except Exception as exc:
                print(f'  {path}: UNVERIFIABLE ({exc})')
        results = defaultdict(dict)
        for interp, items in grouped.items():
            for offset in offsets:
                print(f'  lead={lt}, candidate offset={offset}, interpolate={interp}', flush=True)
                data = None
                try:
                    candidate = replace(s, lead_period_offset=offset)
                    oro = xr.open_zarr(s.orography_path, consolidated=False) if s.orography_encoding else nullcontext(None)
                    with oro as orography, candidate_offset(offset):
                        data = make_leadtime_datasets(candidate, lt, interpolate_analysis=interp,
                                                      materialize=False, orography_ds=orography,
                                                      defer_dataset_creation=True, compute_climatologies=any(not is_saved(p) for _, p, _ in items))
                        for split, path, suffix in items:
                            try:
                                pair = data[split]
                                if not isinstance(pair, dict):
                                    raise ValueError(f'No raw candidate pair for split {split}')
                                if not is_saved(path):
                                    results[path][offset] = reconstruct_candidate(candidate, pair, data, path, suffix, split, offset)
                                    continue
                                target, inp, n, total, refitted = compare_store(candidate, pair, data, path, suffix, offset)
                                print(f'    {path.parent.name}/{path.name} ({n}/{total} times)')
                                print(f'      target: {target}')
                                if inp is not None:
                                    print(f'      input:  {inp}')
                                results[path][offset] = (target.matches, None if inp is None else inp.matches, refitted)
                            except Exception as exc:
                                print(f'    {path.name}: UNVERIFIABLE ({type(exc).__name__}: {exc})')
                                results[path][offset] = None
                except Exception as exc:
                    print(f'    Candidate construction failed: {type(exc).__name__}: {exc}')
                    for _, path, _ in items:
                        results[path][offset] = None
                finally:
                    if data is not None:
                        for key in ('train', 'val', 'test'):
                            pair = data.get(key)
                            if isinstance(pair, dict):
                                for ds in pair.values():
                                    ds.close()
                        for key in ('x_clim', 'y_clim'):
                            if data.get(key) is not None:
                                data[key].close()
                    data = None
                    gc.collect()
        for _, path, _ in stores:
            values = results[path]
            matching = [o for o, v in values.items() if v is not None and v[0]]
            unknown = [o for o in offsets if values.get(o) is None]
            if len(matching) > 1:
                status = 'AMBIGUOUS (multiple targets match)'
            elif len(matching) == 1 and unknown:
                status = f'PARTIAL (offset {matching[0]} matches; other candidates unverified)'
            elif len(matching) == 1:
                o = matching[0]
                status = 'CONFIGURED OFFSET MATCHES' if o == s.lead_period_offset else f'OFFSET MISMATCH: saved target matches {o}, configured {s.lead_period_offset}'
                if values[o][1] is False:
                    status += ' [WARNING: normalized input differs]'
                if len(offsets) == 1:
                    status += ' [no distinct alternative offset tested]'
            elif unknown:
                status = 'UNVERIFIABLE (candidate error or missing evidence)'
            else:
                status = 'NO MATCH (check historical preprocessing/data/normalization)'
            if is_saved(path) and any(v is not None and v[2] for v in values.values()):
                status += ' [candidate-refitted normalizers; historical statistics not independently verified]'
            if not is_saved(path):
                if len(matching) == 1 and not unknown:
                    status = f'LOG EVIDENCE: offset {matching[0]} matches historical {values[matching[0]][2]} (configured {s.lead_period_offset}); no saved target identity check'
                else:
                    status = f'RECONSTRUCTED: {len(matching)} log matches, {len(unknown)} unverified candidates; no saved target identity check'
            print(f'  RESULT {path.parent.name}/{path.name}: {status}')


def main():
    if NORMALIZED_SOURCE not in {'saved', 'reconstructed', 'auto'}:
        raise ValueError(f'Invalid {NORMALIZED_SOURCE=}')
    if LOG_METRIC_MODE not in {'streaming', 'full'}:
        raise ValueError(f'Invalid {LOG_METRIC_MODE=}')
    if NORMALIZED_SOURCE != 'saved' and LOG_METRIC_MODE == 'streaming':
        verify_streaming_metric()
    if RECONSTRUCTION_TIMES_PER_BATCH < 1:
        raise ValueError('Invalid reconstruction batch size')
    filters = dict(FILTERS)
    if VARIABLES is not None:
        filters['var_fc'] = set(VARIABLES)
    if REGIONS is not None:
        filters['region_name'] = set(REGIONS)
    if MAX_TIMES is not None and MAX_TIMES < 1 or TIMES_PER_BATCH < 1:
        raise ValueError('Invalid audit time settings')
    settings = list(get_experiment_configs(EXPERIMENTS_ROOT, **filters))
    print(f'Found {len(settings)} matching experiment(s) in {EXPERIMENTS_ROOT}')
    for s in settings:
        try:
            audit(s)
        except Exception as exc:
            print(f'UNVERIFIABLE {s.output_name}: {type(exc).__name__}: {exc}')


if __name__ == '__main__':
    main()
