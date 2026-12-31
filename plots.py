#!/usr/bin/env python3
"""Reproduce the statistical figures for the fusion-boundary study.

Run: python plots.py
Dependencies: Python 3.10+, NumPy, Matplotlib.
Data source: results/graph_default/.
Latency is in milliseconds; MB denotes 10**6 bytes. No GPU is required.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

from measurements import DATA as raw_dir, attention, cohorts, efficiency as widths, read


def load_data():
    data = {}
    attn = sorted(widths(),key=lambda x:x['C'])
    data['attention_efficiency'] = dict(
        channels=[x['C'] for x in attn], tokens=attn[0]['N'], window_tokens=attn[0]['w']**2,
        compiled_ms=[x['torch_ref'] for x in attn], selected_ms=[x['best_ms'] for x in attn])
    points = read(raw_dir/'l4/sublayer/l4_route_scan_23.json')['points']
    for w in (8,16):
        cells = {int(x['C']/4):attention(x) for x in points if x['h']==4 and x['w']==w}
        dims=sorted(cells)
        table={'dimensions':dims}
        for key,name in zip(['torch_ref','q1','q2','q3','q4'],['base','ABC','A|BC','AB|C','A|B|C']):
            table[name]=[cells[d][key] for d in dims]
        data[f'attention_window{w}']=table
    _,ffn,_=cohorts()
    for r in (2,4):
        devices={}
        for gpu,label in [('T4','t4'),('L4','l4'),('A100','a100_40gb')]:
            rows=sorted([x for x in ffn if x['gpu']==label and x['r']==r],key=lambda x:x['C'])
            devices[gpu]=dict(channels=[x['C'] for x in rows], fused_ms=[x['hsf_ms'] for x in rows],
                              external_ms=[x['staged_ms'] for x in rows])
        data[f'ffn_expansion{r}']=devices
    l4=data['ffn_expansion4']['L4']
    data['ffn_efficiency']=dict(channels=l4['channels'],tokens=65536,expansion=4,
                               compiled_ms=l4['external_ms'],fused_ms=l4['fused_ms'])
    return data


DATA = load_data()

def configure() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.3, "lines.linewidth": 1.4,
        "lines.markersize": 4.3, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def canvas():
    fig = plt.figure(figsize=(3.48, 2.45))
    ax = fig.add_axes((0.17, 0.22, 0.80, 0.73))
    ax.tick_params(width=0.6, length=3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', linewidth=0.45, alpha=0.55)
    return fig, ax


def save(fig, output: Path, name: str) -> None:
    fig.savefig(output / (name + '.pdf'), metadata={
        'Title': name.replace('_', ' '), 'Creator': 'Matplotlib',
        'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def channel_axis(ax, x: np.ndarray) -> None:
    ax.set_xscale('log', base=2)
    ax.set_xticks(x)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel(r'Channel width $C$')
    ax.set_xlim(56, 580)


def efficiency(output: Path) -> None:
    for key, filename, mode in [
        ('attention_efficiency', 'attention_efficiency', 'attention'),
        ('ffn_efficiency', 'ffn_efficiency', 'ffn'),
    ]:
        d = DATA[key]
        x = np.asarray(d['channels'], dtype=float)
        if mode == 'attention':
            work = 8 * d['tokens'] * x * x + 4 * d['tokens'] * d['window_tokens'] * x
            second, label = 'selected_ms', 'Selected fusion strategy'
        else:
            work = 4 * d['tokens'] * d['expansion'] * x * x
            second, label = 'fused_ms', r'Hidden streaming ($\mathcal{F}_{\mathrm{H}}$)'
        fig, ax = canvas()
        for field, name, marker, ls, color in [
            ('compiled_ms', 'Compiled graph baseline', 's', '--', '#4c566a'),
            (second, label, '^', '-', '#1f77b4'),
        ]:
            latency = np.asarray(d[field], dtype=float)
            ax.plot(x, work / latency / 1e9, marker=marker, linestyle=ls,
                    color=color, label=name)
        channel_axis(ax, x)
        ax.set_ylabel('Effective throughput (TFLOP/s)')
        ax.set_ylim(0, 52 if mode == 'ffn' else 50)
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.legend(loc='lower right', frameon=False, handlelength=2.1,
                  borderpad=0.1, labelspacing=0.35)
        save(fig, output, filename)


def attention_sweeps(output: Path) -> None:
    labels = {
        'ABC': r'$\mathcal{P}_{\mathrm{F}}$',
        'A|BC': r'$\mathcal{P}_{\mathrm{Q}}$',
        'AB|C': r'$\mathcal{P}_{\mathrm{O}}$',
        'A|B|C': r'$\mathcal{P}_{\mathrm{S}}$',
    }
    colors = {'ABC': '#1f77b4', 'A|BC': '#d95f02', 'AB|C': '#2ca02c', 'A|B|C': '#9467bd'}
    for key in ['attention_window8', 'attention_window16']:
        d = DATA[key]
        fig, ax = canvas()
        ax.plot(d['dimensions'], d['base'], marker='x', linestyle=(0, (3, 1.5)),
                color='#6c757d', linewidth=1.15, markersize=4.5, label='Baseline')
        for p, marker, ls in zip(labels, ['o', 's', '^', 'D'], ['-', '--', '-.', ':']):
            values = [np.nan if t is None else t for t in d[p]]
            ax.plot(d['dimensions'], values, marker=marker, linestyle=ls,
                    color=colors[p], label=labels[p])
        ax.set_xlabel(r'Per-head dimension $d_h$ ($h=4$)')
        ax.set_ylabel('Sublayer latency (ms)')
        ax.set_xticks(d['dimensions'])
        ax.set_xlim(12, max(d['dimensions']) + 4)
        ax.set_yscale('log')
        if key == 'attention_window8':
            ax.set_ylim(0.028, 1.65)
            ax.set_yticks([0.03, 0.05, 0.1, 0.2, 0.5, 1.0])
            ax.set_yticklabels(['0.03', '0.05', '0.1', '0.2', '0.5', '1.0'])
        else:
            ax.set_ylim(0.055, 0.75)
            ax.set_yticks([0.06, 0.1, 0.2, 0.4, 0.7])
            ax.set_yticklabels(['0.06', '0.1', '0.2', '0.4', '0.7'])
        ax.minorticks_off()
        ax.legend(loc='upper left', ncol=2, frameon=False,
                  handlelength=2.0, columnspacing=0.65,
                  labelspacing=0.22, borderpad=0.1)
        save(fig, output, key)


def ffn_speedups(output: Path) -> None:
    colors = {'T4': '#d95f02', 'L4': '#1f77b4', 'A100': '#2ca02c'}
    for r in (2, 4):
        fig, ax = canvas()
        for (gpu, d), marker, ls in zip(
                DATA[f'ffn_expansion{r}'].items(),
                ['o', 's', '^'], ['-', '--', '-.']):
            x = np.asarray(d['channels'], dtype=float)
            ratio = np.asarray(d['external_ms']) / np.asarray(d['fused_ms'])
            ax.plot(x, ratio, marker=marker, linestyle=ls, color=colors[gpu], label=gpu)
        ax.axhline(1.0, linestyle=':', color='#444444', linewidth=0.95, zorder=0)
        channel_axis(ax, x)
        ax.set_yscale('log', base=2)
        ax.set_ylim(0.32, 4.2)
        ax.set_yticks([0.5, 1, 2, 4])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylabel(r'Speedup, $T_{\mathcal{F}_{\mathrm{S}}}/T_{\mathcal{F}_{\mathrm{H}}}$')
        ax.legend(loc='lower left', ncol=3, frameon=False,
                  handlelength=1.8, columnspacing=0.8, borderpad=0.1)
        save(fig, output, f'ffn_speedup_r{r}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent / 'figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure()
    efficiency(args.output)
    attention_sweeps(args.output)
    ffn_speedups(args.output)


if __name__ == '__main__':
    main()
