"""Export the measurements behind the figures, counters and network tables. CPU only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results/graph_default'
OUT = ROOT / 'analysis'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(name, rows):
    with (OUT / (name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def attention(cell, shift=0):
    tags = ['torch_ref','q1','q2','q3','q4']
    runs = {k:cell['variants'][f'{k}/s{shift}'] for k in tags}
    ms = {k:v['graph_ms'] if v['status']=='ok' and v['correctness']['pass']
          else None for k,v in runs.items()}
    best = min((k for k in tags[1:] if ms[k]),key=ms.get)
    return dict(**ms,winner=best,best_ms=ms[best],speedup=ms['torch_ref']/ms[best])


def counter_rows():
    for f in sorted((DATA/'l4/ncu').glob('*profiles.json')):
        record = read(f)
        for case in record.get('attention',[])+record['ffn']:
            kernels = case['kernels']
            main = next(k['metrics'] for k in kernels if k['kernel_name']=='main_kernel')
            def total(key):
                return sum(k['metrics'][key]['value'] for k in kernels)
            def value(key):
                return main[key]['value']
            assert all(k['metrics']['gpu__time_duration.sum']['unit']=='ns' for k in kernels)
            yield dict(name=case['spec']['name'],launches=len(kernels),
                       ms=total('gpu__time_duration.sum')/1e6,
                       read_MB=total('dram__bytes_read.sum')/1e6,
                       write_MB=total('dram__bytes_write.sum')/1e6,
                       grid=value('launch__grid_size'),registers=value('launch__registers_per_thread'),
                       shared_KiB=value('launch__shared_mem_per_block_dynamic')/1024,
                       occupancy_pct=value('sm__warps_active.avg.pct_of_peak_sustained_active'),
                       local_loads=value('smsp__inst_executed_op_local_ld.sum'),
                       local_stores=value('smsp__inst_executed_op_local_st.sum'))


def cohorts():
    cross,ffn,blocks=[],[],[]
    for gpu in ['t4','l4','a100_40gb']:
        p = DATA/gpu/'sublayer'
        for c in read(p/f'attention_perf_{gpu}.json')['cells']:
            for shift in (0,1):
                cross.append(dict(gpu=gpu,case=c['name'],B=c['B'],N=c['N'],C=c['C'],
                                  h=c['h'],w=c['w'],shift=shift,**attention(c,shift)))
        for c in read(p/f'ffn_perf_{gpu}.json')['cells']:
            v = c['variants']
            hsf,staged = v['hsf']['graph_ms'],v['torch_ref']['graph_ms']
            ffn.append(dict(gpu=gpu,C=c['C'],r=c['r'],hsf_ms=hsf,staged_ms=staged,speedup=staged/hsf))
        for f in sorted((DATA/gpu/'e2e_unet').glob('*.json')):
            for b in read(f)['blocks']:
                blocks.append(dict(gpu=gpu,case=b['name'],**b['shape'],speedup=b['speedup']))
    return cross,ffn,blocks


def efficiency():
    rows=[]
    for c in read(DATA/'l4/sublayer/l4_operator_efficiency.json')['cells']:
        m = attention(c)
        rows.append(dict(C=c['C'],N=c['N'],h=c['h'],w=c['w'],**m))
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cross,ffn,blocks=cohorts()
    save('attention',cross)
    save('ffn',ffn)
    save('unet_blocks',blocks)
    save('counters',list(counter_rows()))
    save('efficiency',efficiency())
