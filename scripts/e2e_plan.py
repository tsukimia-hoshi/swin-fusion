import json
from pathlib import Path


def unet_key(B):
    return f'unet_b{B}'


def swinir_key(model, H, W, B):
    return f'{model}_{H}x{W}_b{B}'


def unet_manifest(batches=(1, 4)):
    models = {}
    for B in batches:
        blocks = {}
        for group, stages in [('enc', [(512,64,1),(256,128,2),(128,256,4)]), ('dec', [(256,128,2),(512,64,1)])]:
            for i, (H,C,h) in enumerate(stages):
                for j in range(8):
                    blocks[f'{group}.{i}.{j}'] = dict(B=B,H=H,W=H,C=C,h=h,w=8,r=2,shift=0 if j%2 == 0 else 4)
        models[unet_key(B)] = blocks
    return {'models': models}


SWINIR_CONFIGS = [(m,H,H,B) for m in ('swinir_s','swinir_m') for H,B in ((128,1),(128,4),(256,1))]


def swinir_manifest(configs=SWINIR_CONFIGS):
    models = {}
    for model,H,W,B in configs:
        C, layers = (60,4) if model == 'swinir_s' else (180,6)
        blocks = {}
        for i in range(layers):
            for j in range(6):
                blocks[f'layers.{i}.blocks.{j}'] = dict(B=B,H=H,W=W,C=C,h=6,w=8,r=2,shift=0 if j%2 == 0 else 4)
        models[swinir_key(model,H,W,B)] = blocks
    return {'models': models}


def load_plan(path, gpu, key, expected):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('gpu') != gpu:
        raise ValueError(f'plan GPU {data.get("gpu")!r} does not match {gpu!r}')
    models = data.get('models')
    if not isinstance(models, dict) or key not in models or not isinstance(models[key], dict):
        raise ValueError(f'missing program {key} in plan')
    plan = models[key]
    if set(plan) != set(expected):
        raise ValueError(f'{key} block names mismatch: missing={sorted(set(expected)-set(plan))}, extra={sorted(set(plan)-set(expected))}')
    for name, route in plan.items():
        if not isinstance(route, dict) or set(route) != {'attention','ffn'} or route['attention'] not in ('q1','q2','q3','q4') or route['ffn'] not in ('hsf','staged'):
            raise ValueError(f'invalid route for {key}/{name}: {route!r}')
    return plan


def validate_blocks(net, block_type, B, expected):
    actual = {}
    for name, block in net.named_modules():
        if isinstance(block, block_type):
            H,W = block.input_resolution
            actual[name] = dict(B=B,H=H,W=W,C=block.dim,h=block.num_heads,w=block.window_size,r=block.mlp_ratio,shift=block.shift_size)
    if actual != expected:
        raise ValueError('network block names or shapes do not match plan inputs')


if __name__ == '__main__':
    models = unet_manifest()['models']
    models.update(swinir_manifest()['models'])
    print(json.dumps({'models': models}, indent=2))
