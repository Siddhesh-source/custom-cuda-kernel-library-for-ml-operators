"""T4 warm-cache rooflines and bandwidth plots for operations without FLOP counts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/sm_75"
OUT = DATA / "plots"


def intensity(tflops, gbps):
    """Convert decimal TFLOP/s and GB/s to FLOP/byte."""
    if gbps <= 0 or tflops <= 0:
        raise ValueError("both rates must be positive")
    return 1000 * tflops / gbps


def read(path):
    frame = pd.read_csv(path, comment="#")
    return frame.query("gate == 'PASS' and cache == 'warm' and median_us > 0").copy()


def render():
    OUT.mkdir(exist_ok=True)
    for folder, family in [('tensor_cores', 'matmul'), ('softmax_variants', 'softmax'),
                           ('layernorm_variants', 'layernorm')]:
        directory = DATA / folder
        files = sorted(directory.glob('*.csv'))
        if not files:
            continue
        peaks = json.loads((directory / f'peaks_{family}.json').read_text())
        rows = pd.concat([read(path) for path in files], ignore_index=True)
        rows['group'] = np.where(rows.impl.str.startswith('ccml'), 'CCML', 'Baseline')
        for (op, dtype), group in rows.groupby(['op', 'dtype']):
            best = group.loc[group.groupby(['tag', 'group']).median_us.idxmin()]
            roof = best.tflops.gt(0).all()
            fig, ax = plt.subplots(figsize=(8, 5))
            for label, color, marker in [('CCML', '#0072B2', 'o'), ('Baseline', '#D55E00', 'x')]:
                subset = best[best.group == label]
                if subset.empty:
                    continue
                x = [intensity(a, b) for a,b in zip(subset.tflops, subset.gbps)] if roof else subset.cols
                ax.scatter(x, subset.tflops if roof else subset.gbps, label=f'Fastest {label} per shape',
                           color=color, marker=marker, alpha=.75)
            for kind, style in [('theory', '--'), ('measured', '-')]:
                bw = peaks[f'bandwidth_gbps_{kind}']
                if roof:
                    xs = np.geomspace(*ax.get_xlim(), 200) if ax.get_xlim()[0] > 0 else np.geomspace(.1, 10000, 200)
                    key = 'tc_f16' if dtype == 'f16' else 'fp32'
                    ax.plot(xs, np.minimum(xs*bw/1000, peaks[f'{key}_tflops_{kind}']),
                            style, color='0.35', label=f'{key} {kind}')
                else:
                    ax.axhline(bw, ls=style, color='0.35', label=f'Bandwidth {kind}')
            ax.set(xscale='log', yscale='log', xlabel='Arithmetic intensity (FLOP/byte)' if roof else 'Row width (elements)',
                   ylabel='Throughput (TFLOP/s)' if roof else 'Effective bandwidth (GB/s)',
                   title=f'Tesla T4 · {op} · {dtype} · warm cache')
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUT / f'{op}_{dtype}.png', dpi=140)
            plt.close(fig)


if __name__ == '__main__':
    render()
