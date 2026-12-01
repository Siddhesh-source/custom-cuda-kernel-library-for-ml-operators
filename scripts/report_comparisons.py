"""Rebuild warm-cache per-shape comparisons and summary counts used in docs/report.md."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "results/sm_75"
KEY = ["op", "dtype", "tag"]


def main():
    records = []
    for folder in ("tensor_cores", "layernorm_variants", "softmax_variants"):
        data = pd.concat([pd.read_csv(path, comment="#") for path in sorted((DATA/folder).glob("*.csv"))],
                         ignore_index=True)
        for key, shape in data.query("cache == 'warm'").groupby(KEY):
            own = shape.impl.str.startswith("ccml")
            separate = own & shape.algo.str.contains("separate|^add\\+|^mask\\+", regex=True)
            ccml = shape[own & ~separate & shape.gate.eq("PASS")].nsmallest(1, "median_us")
            baselines = shape[~own | separate].copy()
            baselines.loc[separate.reindex(baselines.index), "impl"] = "ccml_separate"
            for impl, candidates in baselines.groupby("impl"):
                base = candidates[candidates.gate.eq("PASS")].nsmallest(1, "median_us")
                record = dict(zip(KEY, key), baseline=impl)
                verdict = "unavailable"
                if len(ccml) and len(base):
                    a, b = ccml.iloc[0], base.iloc[0]
                    verdict = ("win" if a.ci95_hi_us < b.ci95_lo_us else
                               "loss" if b.ci95_hi_us < a.ci95_lo_us else "tie")
                    record.update(ccml_algo=a.algo, ccml_us=a.median_us, baseline_algo=b.algo,
                                  baseline_us=b.median_us, ccml_pct_measured_peak=a.pct_peak_measured)
                records.append(dict(record, verdict=verdict))
    rows = pd.DataFrame(records)
    dest = DATA / "report"
    dest.mkdir(exist_ok=True)
    rows.to_csv(dest/"shapes.csv", index=False)
    rows.groupby(["op", "baseline", "verdict"]).size().unstack(fill_value=0).to_csv(dest/"counts.csv")

    # Follow one shape through each ladder; ratios are meaningful within a session.
    ladders = []
    for folder, op, dtype, tag, algorithms in [
        ("matmul_ladder", "matmul", "f32", "gpt2s.ffn_up.m512",
         ["naive", "tiled", "register_tiled", "vectorized", "double_buffered"]),
        ("tensor_cores", "matmul", "f16", "gpt2s.ffn_up.m512",
         ["double_buffered", "wmma", "mma_sync"]),
        ("layernorm_variants", "layernorm", "f16", "h768.rows512",
         ["two_pass", "welford", "warp_per_row", "vectorized"]),
        ("softmax_variants", "softmax", "f16", "gpt2s.attn.s512",
         ["block_per_row", "online", "warp_per_row"]),
    ]:
        source = DATA / folder / (op + ".csv")
        data = pd.read_csv(source, comment="#")
        previous = None
        for algo in algorithms:
            r = data.query("dtype == @dtype and tag == @tag and cache == 'warm' and "
                           "impl == 'ccml' and algo == @algo and gate == 'PASS'").iloc[0]
            speedup = "" if previous is None else f"{previous / r.median_us:.3f}"
            ladders.append(dict(op=op, dtype=dtype, tag=tag, algo=algo, median_us=r.median_us,
                                step_speedup=speedup, pct_measured_peak=r.pct_peak_measured,
                                source=source.relative_to(DATA).as_posix()))
            previous = r.median_us
    pd.DataFrame(ladders).to_csv(dest/"ladders.csv", index=False)


if __name__ == "__main__":
    main()
