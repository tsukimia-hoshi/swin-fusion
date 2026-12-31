"""Export selector decisions for CPU-defined network manifests."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selector import model
import e2e_plan


def identity(path):
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters', required=True, type=Path)
    parser.add_argument('--gpu', required=True, choices=('l4', 't4', 'a100_40gb'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.parameters.read_text(encoding='utf-8'))
    if data['model']['sha256'] != identity(Path(model.__file__))['sha256']:
        raise ValueError('parameters were fit for a different selector model')
    th = data['params'][args.gpu]
    if set(th) != set(model.P0):
        raise ValueError('parameter keys do not match model')
    manifests = e2e_plan.unet_manifest()['models']
    manifests.update(e2e_plan.swinir_manifest()['models'])
    cache, plans = {}, {}
    for program, blocks in manifests.items():
        plans[program] = {}
        for name, c in blocks.items():
            x = dict(B=c['B'], N=c['B']*c['H']*c['W'], C=c['C'], h=c['h'], w=c['w'], r=c['r'])
            routes = {}
            for kind in ('attention', 'ffn'):
                key = (kind, *(x[k] for k in ('B', 'N', 'C', 'h', 'w', 'r')))
                if key not in cache:
                    cache[key] = model.select(kind, args.gpu, x, th)['selected']
                if cache[key] is None:
                    raise ValueError(f'no feasible {kind} route for {program}/{name}')
                routes[kind] = cache[key]
            plans[program][name] = routes
    out = {'gpu': args.gpu, 'models': plans, 'provenance': {'parameters': identity(args.parameters),
           'model': identity(Path(model.__file__)), 'manifest_source': identity(Path(e2e_plan.__file__)),
           'profile': identity(model.PROFILE_DIR / f'profile_{args.gpu}.json')}}
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
