"""Regenerate the Phase 15 plots and report from the committed experiment inputs."""
from roofline import DATA, OUT, ROOT, plt, pd, np, read, render


def save(ax, name, title, ylabel):
    ax.set(title=title, ylabel=ylabel)
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / (name + '.png'), dpi=145)
    plt.close(ax.figure)


def main():
    render()
    ladder = read(DATA / 'matmul_ladder/matmul.csv').query("dtype == 'f32'")
    times = ladder.pivot_table(index='tag', columns='algo', values='median_us')
    chain = ['naive', 'tiled', 'register_tiled', 'vectorized', 'double_buffered']
    ratio = pd.DataFrame({b: times[a]/times[b] for a,b in zip(chain,chain[1:])})
    ax = ratio.median().plot.bar(color='#0072B2', rot=18)
    ax.axhline(1, color='black', lw=.8)
    save(ax,'ladder','Median per-shape speedup over the preceding step','Speedup (×)')
    tiles = times.filter(regex='^(rt|vec|db)_').dropna(how='all')
    tiles = tiles.div(tiles.min(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10,11))
    im = ax.imshow(tiles, aspect='auto', cmap='viridis_r')
    ax.set_xticks(range(len(tiles.columns)), tiles.columns, rotation=80, fontsize=7)
    ax.set_yticks(range(len(tiles)), tiles.index, fontsize=5)
    fig.colorbar(im, ax=ax, label='Latency / fastest configuration for shape')
    save(ax,'tile_sweep','FP32 tile sweep · warm cache','Shape')
    tc = read(DATA / 'tensor_cores/matmul.csv')
    dt = tc[tc.impl.str.startswith('ccml')].pivot_table(index='tag', columns='dtype',
                                                        values='median_us', aggfunc='min').dropna()
    speeds = dt.rdiv(dt.f32, axis=0).median()
    save(speeds.plot.bar(color='#0072B2',rot=0),'dtype','Fastest CCML · matched shapes','Median speedup over FP32 (×)')
    epi = read(DATA / 'tensor_cores/matmul_epilogue.csv')
    et = epi.query("impl == 'ccml'").pivot_table(index=['tag','dtype'],columns='algo',values='median_us')
    fusion = pd.DataFrame({k: et[k+'+separate']/et['fused_'+k] for k in ['mma_sync','split_k']}).median()
    save(fusion.plot.bar(color='#0072B2',rot=0),'fusion','Matched matmul epilogues','Median separate / fused latency')
    masked = read(DATA / 'softmax_variants/softmax_masked.csv')
    mt = masked.pivot_table(index=['tag', 'dtype'], columns='algo', values='median_us')
    mask_speed = pd.DataFrame({k: mt['mask+' + k] / mt['fused_' + k]
                               for k in ['online', 'warp_per_row']}).median()
    save(mask_speed.plot.bar(color='#0072B2', rot=0), 'softmax_fusion',
         'Matched masked softmax kernels', 'Median separate / fused latency')
    ln = read(DATA / 'layernorm_variants/layernorm_residual.csv')
    lt = ln.pivot_table(index=['tag', 'dtype'], columns='algo', values='median_us')
    ln_speed = pd.Series({k: (lt['add+' + k] / lt['fused_' + k]).median()
                          for k in ['vectorized', 'welford']})
    save(ln_speed.plot.bar(color='#0072B2', rot=0), 'layernorm_fusion',
         'Residual layernorm · warm cache', 'Median separate / fused latency')
    model = read(DATA / 'pytorch_extension/model_latency.csv')
    latency = model.pivot(index='tag', columns='algo', values='median_us')
    eager = latency[['eager', 'eager+ccml']]
    save(eager.plot.bar(color=['#0072B2', '#D55E00'], rot=15), 'model_eager',
         'GPT-2 FP16 · eager forward', 'Median latency (µs)')
    relative = eager['eager+ccml'] / eager['eager']
    metrics = []
    for f in sorted((ROOT/'profiles/sm_89').rglob('*metrics.csv')):
        n = pd.read_csv(f,skiprows=[1])
        if 'launch__registers_per_thread' in n and len(n):
            metrics.append((f, n))
    occ = pd.concat([n for _,n in metrics])
    fig, ax = plt.subplots()
    ax.scatter(occ.launch__registers_per_thread,occ['sm__warps_active.avg.pct_of_peak_sustained_active'],color='#0072B2')
    ax.set_xlabel('Registers per thread')
    save(ax,'occupancy','Local sm_89 · profiled kernel launches','Achieved active warps (% of peak)')
    doc = ['# Phase 15 experiments','', 'All T4 comparisons use passing, warm-cache rows. Speedups pair the same shape within a session before taking the median. Baseline includes eligible vendor and framework implementations. Rooflines use the ratio of throughput to effective bandwidth. Row-wise CSVs omit FLOP counts, so their plots show bandwidth against row width. Ceilings come from each session’s peak JSON. BF16 matmul uses the FP32 SIMT ceiling on T4.', '']
    def section(title,question,data,plot,findings):
        doc.extend([f'## {title}', '',question,'',f'Data: `{data}`',''])
        if plot:
            doc.extend([f'![{title}](../../results/sm_75/plots/{plot}.png)',''])
        doc.extend(['- '+x for x in findings]+['','Reproduce with `python scripts/plots.py`.',''])
    section('Tile sweep','How much does tile choice change latency?', 'results/sm_75/matmul_ladder/matmul.csv','tile_sweep',
            [f'The slowest tested tile costs {tiles.max(axis=1).median():.2f}× the fastest at the median shape.','Cells compare configurations within a row.','Blank cells lack a passing measurement.'])
    odd = tc[tc.tag.str.contains('odd',case=False)]
    section('Shape sweep','Does shape affect achieved matmul throughput?', 'results/sm_75/tensor_cores/matmul.csv','matmul_f16',
            [f'The sweep includes {tc.tag.nunique()} passing shape tags, including {odd.tag.nunique()} tagged odd.', 'Each marker selects the lowest measured latency in its group.', 'The ceilings describe this T4 session.'])
    section('Dtype comparison','How does the fastest CCML implementation change with dtype?', 'results/sm_75/tensor_cores/matmul.csv','dtype',
            [f'{k}: median {v:.2f}× FP32 speed across matched shapes.' for k,v in speeds.items()])
    section('Occupancy versus registers','How much occupancy did the profiled kernels achieve?', 'profiles/sm_89/**/*metrics.csv','occupancy',
            [f'Register counts span {occ.launch__registers_per_thread.min():g}–{occ.launch__registers_per_thread.max():g} per thread.','Points represent individual profiled launches.','Shared memory and block geometry also affect occupancy.'])
    section('Vectorized versus scalar','What changes from register tiling to vectorized loads?', 'results/sm_75/matmul_ladder/matmul.csv','ladder',
            [f'Median paired speedup is {ratio.vectorized.median():.2f}×.', 'The comparison uses default variants for both steps.', 'The step also changes shared-memory layout.'])
    section('Fusion versus separate','Does fusing the epilogue reduce latency?', 'results/sm_75/tensor_cores/matmul_epilogue.csv','fusion',
            [f'{k}: median separate/fused latency {v:.2f}×.' for k,v in fusion.items()]+[f'Residual layernorm: {k} median {v:.2f}× separate/fused.' for k,v in ln_speed.items()])
    doc.extend(['Masked softmax pairs from `results/sm_75/softmax_variants/softmax_masked.csv`: '
                + ', '.join(f'{k} {v:.2f}×' for k, v in mask_speed.items()) + '.',
                '', '![Masked softmax fusion](../../results/sm_75/plots/softmax_fusion.png)', ''])
    doc.extend(['![Layernorm fusion](../../results/sm_75/plots/layernorm_fusion.png)', ''])
    section('End-to-end latency','Does swapping kernels speed up GPT-2?', 'results/sm_75/pytorch_extension/model_latency.csv','model_eager',
            [f'Eager CCML / stock latency spans {relative.min():.2f}–{relative.max():.2f}×.', 'Each pair uses the same batch and sequence length.', 'The CSV also records compiled and CUDA graph forwards.'])
    doc.extend(['## Step-wise ablation','','Removing each step means reverting to its predecessor in the optimization log. The cost is predecessor latency divided by successor latency on matched shapes. These comparisons cannot isolate interactions or predict leave-one-out effects on the final kernel.','','| Optimization | Removed / predecessor | Median cost |','|---|---|---:|'])
    doc.extend([f'| {b} | {a} | {ratio[b].median():.2f}× |' for a,b in zip(chain,chain[1:])])
    doc.extend(['','## Nsight Compute evidence','','Kaggle blocks access to performance counters (local.md L3). These measurements come from the local sm_89 GPU. Values follow launch order in each CSV.','','| Optimization comparison | Counter CSV | Registers/thread |','|---|---|---:|'])
    for f,n in metrics:
        path=f.relative_to(ROOT).as_posix()
        doc.append(f'| {f.stem.split("_metrics")[0]} | [{f.name}](../../{path}) | '+', '.join(map(str,n.launch__registers_per_thread))+' |')
    (ROOT/'docs/results/phase-15-experiments.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
