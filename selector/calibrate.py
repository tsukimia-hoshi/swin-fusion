"""Fit BCM compute coefficients with cross-GPU LOGO on representative shapes."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import model

PROTOCOL = 'graph_default_ref_v1'
CORE = {
    'cal5_attn_B4_64x64_C80_h8_w16': ('attention', 4, 16384, 80, 8, 16, 0),
    'cal5_attn_B1_128x256_C48_h1_w8': ('attention', 1, 32768, 48, 1, 8, 0),
    'cal5_attn_B1_256x256_C48_h1_w8': ('attention', 1, 65536, 48, 1, 8, 0),
    'cal5_ffn_N65536_C128_r2': ('ffn', 1, 65536, 128, 0, 0, 2),
    'cal5_ffn_N65536_C512_r2': ('ffn', 1, 65536, 512, 0, 0, 2),
}
DEFAULT_GROUPS = (
    'cal5_attn_B4_64x64_C80_h8_w16',
    'cal5_attn_B1_256x256_C48_h1_w8',
    'cal5_ffn_N65536_C512_r2',
)


def identity(path):
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def load_core(path, gpu, groups=DEFAULT_GROUPS):
    meta = path.with_suffix('.metadata.json')
    metadata = json.loads(meta.read_text(encoding='utf-8'))
    tag = metadata['gpu_tag']
    kernel_dir = Path(__file__).resolve().parents[1] / 'kernel'
    for name in (f'ln_swin_attention_q{q}.py' for q in (1, 2, 3, 4)):
        if metadata['kernel_sha256'].get(name) != identity(kernel_dir / name)['sha256']:
            raise ValueError(f'{path}: {name} measurements do not match the deployment kernel')
    if tag != gpu and not (gpu == 'a100_40gb' and tag == 'a100'):
        raise ValueError(f'{path}: GPU {tag!r}, expected {gpu!r}')
    family = 'a100' if gpu == 'a100_40gb' else gpu
    found, errors = {}, []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('protocol') != PROTOCOL:
            raise ValueError(f'{path}: expected protocol {PROTOCOL}; got {row.get("protocol")!r}')
        c = row['case']
        if c['split'] != 'cal_core5':
            continue
        cid = c['id']
        if cid in CORE and cid not in groups:
            continue
        if cid in found or cid not in CORE:
            errors.append(f'duplicate or unexpected core case {cid}')
            continue
        actual = tuple(c[k] for k in ('kind', 'B', 'N', 'C', 'h', 'w', 'r'))
        if actual != CORE[cid]:
            errors.append(f'{cid}: shape mismatch {actual}')
            continue
        measured = {}
        for v in row.get('variants', {}).values():
            route, ms = v.get('route'), v.get('graph_ms')
            if (route in model.ROUTES[c['kind']] and v.get('status') == 'ok'
                    and v.get('correctness', {}).get('pass') is True
                    and v.get('correctness', {}).get('finite') is True
                    and isinstance(ms, (int, float)) and not isinstance(ms, bool)
                    and math.isfinite(ms) and ms > 0):
                measured[route] = min(measured.get(route, math.inf), ms * 1e-3)
        if row.get('status') != 'ok' or len(measured) < 2:
            errors.append(f'{cid}: failed or insufficient measured eligible routes {list(measured)}')
            continue
        found[cid] = {'gpu': family, 'kind': c['kind'],
                      'x': {k: c[k] for k in ('B', 'N', 'C', 'h', 'w', 'r')}, 'meas': measured}
    missing = sorted(set(groups) - set(found))
    if missing:
        errors.append(f'missing/failed core cases: {missing}')
    if errors:
        raise ValueError(f'{path}: ' + '; '.join(errors))
    return [found[cid] for cid in groups], {'measurements': identity(path), 'metadata': identity(meta)}


def fit(train):
    keys = list(model.P0)
    z0 = np.log([model.P0[k] for k in keys])
    def objective(z):
        th = dict(zip(keys, np.exp(z)))
        score, count = 0., 0
        for case in train:
            pairs = {}
            for route, measured in case['meas'].items():
                prediction = model.predict(case['kind'], route, case['gpu'], case['x'], th)
                pairs[route] = (math.log(prediction) if prediction < math.inf else math.log(measured) + 3., math.log(measured))
            for first, second in itertools.combinations(pairs, 2):
                dp = pairs[first][0] - pairs[second][0]
                dm = pairs[first][1] - pairs[second][1]
                hinge = max(0., -np.sign(dm) * dp + .05) if dm != 0 else 0.
                score += abs(dm) * hinge * hinge + .1 * (dp - dm) ** 2
                count += 1
        return score / count + 1e-3 * np.sum((z - z0) ** 2)
    result = minimize(objective, z0, method='Powell', options=dict(maxiter=4000, xtol=1e-3, ftol=1e-6))
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f'Powell fit failed: {result.message}')
    return dict(zip(keys, map(float, np.exp(result.x)))), float(result.fun)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for gpu in ('l4', 't4', 'a100_40gb'):
        parser.add_argument('--' + gpu.replace('_', '-'), required=True, type=Path, dest=gpu)
    parser.add_argument('--groups', nargs='+', choices=tuple(CORE), default=DEFAULT_GROUPS,
                        help='Calibration shape IDs per training GPU; defaults to the representative three.')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if len(set(args.groups)) != len(args.groups) or {CORE[c][0] for c in args.groups} != {'attention', 'ffn'}:
        parser.error('--groups requires distinct IDs covering both attention and FFN')
    cases, sources = {}, {}
    for gpu in ('l4', 't4', 'a100_40gb'):
        cases[gpu], sources[gpu] = load_core(getattr(args, gpu), gpu, args.groups)
    params, objectives = {}, {}
    for held in cases:
        train = [case for gpu, values in cases.items() if gpu != held for case in values]
        params[held], objectives[held] = fit(train)
    result = {'protocol': PROTOCOL, 'training_split': 'cal_core5', 'training_groups': list(args.groups),
              'model': identity(Path(model.__file__)),
              'measurements': sources, 'params': params, 'objective': objectives}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
