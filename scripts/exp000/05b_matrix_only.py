"""EXP-000 follow-up (skeptic, approved 2026-11-14): matrix-only relative change.

Recomputes the per-layer relative change over the 4 weight matrices only (att_proj, attn_out,
ff_proj, ff_out), excluding RMSNorm gain vectors, from the per-tensor rows of weight_diff.csv
(||W_a||, ||W_b - W_a|| per tensor). No weights are re-read. The A3 lineage rule stays on the
block metric (lineage.csv); this file is a secondary report.
"""
import argparse
import csv
import statistics

import pandas as pd

from knr.ladder import append_run_meta, load_config, results_dir

MATRICES = ["att_proj", "attn_out", "ff_proj", "ff_out"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    d = results_dir(cfg)
    wd = pd.read_csv(d / "weight_diff.csv")
    t = wd[wd.tensor.isin(MATRICES) & (wd.layer != "ln_f")].copy()
    t["layer"] = t.layer.astype(int)
    t["na2"] = t.norm_a ** 2
    t["nd2"] = t.norm_diff ** 2
    g = t.groupby(["comparison", "kind", "layer"])[["na2", "nd2"]].sum().reset_index()
    g["rel_change"] = (g.nd2 / g.na2) ** 0.5
    g[["comparison", "kind", "layer", "rel_change"]].to_csv(d / "weight_diff_matrix_only.csv", index=False,
                                                           lineterminator="\n")
    perm = g[g.comparison == "molmo2_er|permuted"].set_index("layer").rel_change
    perm_med = statistics.median(perm)
    rows = []
    for comp, s in g.groupby("comparison", sort=False):
        s = s.set_index("layer").rel_change
        ratio_layer = (s / perm).max()
        rows.append([comp, s.index.size, f"{statistics.median(s):.6g}", f"{s.min():.6g}", f"{s.max():.6g}",
                     f"{perm_med:.6g}", f"{statistics.median(s) / perm_med:.4f}", f"{ratio_layer:.4f}"])
    with open(d / "lineage_matrix_only.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["comparison", "n_layers", "median_over_layers", "min", "max", "permuted_median",
                    "ratio_to_permuted_median", "max_per_layer_ratio_to_permuted"])
        w.writerows(rows)
    append_run_meta(cfg, "followup_matrix_only", {"permuted_median_matrix_only": perm_med})
    for r in rows:
        print(f"  {r[0]:38s} median={r[2]:>9s} ratio={r[6]} max_layer_ratio={r[7]}")


if __name__ == "__main__":
    main()
