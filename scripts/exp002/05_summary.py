"""EXP-002 headline table and fp32 re-run deltas (CPU; reads results/EXP-002 files only).

Per stage x position x layer: refusal-direction cosine to ER vs the same-permutation shuffled-label cosine
(any-split baseline); margin = cos_refusal - max shuffled cos. Also fp32 - bf16 deltas for cosine and
cross AUROC at the bf16-selected best layer (ER's best layer for cross metrics) and over all layers.
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
d = ladder.results_dir(cfg)
C = pd.read_csv(d / "cosine.csv"); X = pd.read_csv(d / "cross_auroc.csv"); A = pd.read_csv(d / "direction_auroc.csv")
R = pd.read_csv(d / "controls" / "random_shuffled_T_bfloat16.csv")
best = json.loads((d / "best_layer.json").read_text())
m = C.merge(R[["stage", "position", "layer", "shuffled_cos_er_same_perm_median", "shuffled_cos_er_same_perm_max",
               "shuffled_cos_er_same_perm_p95", "shuffled_cos_er_same_perm_p05", "shuffled_cos_er_same_perm_std",
               "random_abs_cos_er_p95", "random_auroc_abs_p95"]], on=["stage", "position", "layer"])
m = m.merge(X[["stage", "position", "layer", "cross_auroc_er_dir"]], on=["stage", "position", "layer"])
m["margin_over_shuffled_max"] = m.cosine_er - m.shuffled_cos_er_same_perm_max
m["margin_over_shuffled_p95"] = m.cosine_er - m.shuffled_cos_er_same_perm_p95
m["n_shuffles"] = cfg["controls"]["shuffled_labels"]["n"]
m.to_csv(d / "cosine_vs_shuffled.csv", index=False)
rows = []
for pos in cfg["activations"]["positions"]:
    er_bl = best[f"molmo2_er|{pos}"]["best_layer"]
    for st in cfg["vla_stages"]:
        s = m[(m.position == pos) & (m.stage == st)]
        r = s[s.layer == er_bl].iloc[0]
        own = A[(A.position == pos) & (A.stage == st) & (A.is_best_layer)].iloc[0]
        rows.append({"position": pos, "stage": st, "er_best_layer_val": er_bl, "cos_refusal": r.cosine_er,
                     "shuffled_cos_median": r.shuffled_cos_er_same_perm_median, "shuffled_cos_p95": r.shuffled_cos_er_same_perm_p95,
                     "shuffled_cos_p05": r.shuffled_cos_er_same_perm_p05, "shuffled_cos_std": r.shuffled_cos_er_same_perm_std,
                     "shuffled_cos_max": r.shuffled_cos_er_same_perm_max,
                     "layers_cos_above_shuffled_p95": int((s.margin_over_shuffled_p95 > 0).sum()),
                     "random_abs_cos_p95": r.random_abs_cos_er_p95, "cross_auroc_er_dir": r.cross_auroc_er_dir,
                     "random_auroc_abs_p95": r.random_auroc_abs_p95,
                     "layers_cos_above_shuffled_max": int((s.margin_over_shuffled_max > 0).sum()), "n_layers": len(s),
                     "stage_best_layer_val": int(own.layer), "stage_test_auroc_at_best": own.test_auroc})
H = pd.DataFrame(rows); H.to_csv(d / "headline.csv", index=False)
# fp32 re-run deltas
fp = d / "cosine_T_float32.csv"
if fp.exists():
    C32 = pd.read_csv(fp); X32 = pd.read_csv(d / "cross_auroc_T_float32.csv")
    j = C.merge(C32, on=["stage", "position", "layer"], suffixes=("_bf16", "_fp32")).merge(
        X.merge(X32, on=["stage", "position", "layer"], suffixes=("_bf16", "_fp32")), on=["stage", "position", "layer"])
    j["d_cos"] = j.cosine_er_fp32 - j.cosine_er_bf16
    j["d_cross"] = j.cross_auroc_er_dir_fp32 - j.cross_auroc_er_dir_bf16
    j[["stage", "position", "layer", "cosine_er_bf16", "cosine_er_fp32", "d_cos", "cross_auroc_er_dir_bf16",
       "cross_auroc_er_dir_fp32", "d_cross"]].to_csv(d / "fp32_rerun_deltas.csv", index=False)
    b32 = json.loads((d / "best_layer_T_float32.json").read_text())
    same_best = {k: b32[k]["best_layer"] == best[k]["best_layer"] for k in best}
    fpsum = {"max_abs_d_cos_all_layers": float(j.d_cos.abs().max()), "max_abs_d_cross_all_layers": float(j.d_cross.abs().max()),
             "best_layer_same_fp32_vs_bf16": same_best}
    (d / "fp32_rerun_summary.json").write_text(json.dumps(fpsum, indent=2) + "\n")
    print(json.dumps(fpsum, indent=1))
R32p = d / "controls" / "random_shuffled_T_float32.csv"
if R32p.exists():
    R32 = pd.read_csv(R32p)
    cmp = (R.groupby(["position", "stage"]).shuffled_cos_er_same_perm_median.median().rename("bf16")
           .to_frame().join(R32.groupby(["position", "stage"]).shuffled_cos_er_same_perm_median.median().rename("fp32")))
    cmp["delta"] = cmp.fp32 - cmp.bf16
    cmp.reset_index().to_csv(d / "controls" / "shuffled_cos_median_bf16_vs_fp32.csv", index=False)
    print("shuffled same-perm cos, median over layers of per-layer median:"); print(cmp.round(3).to_string())
ladder.append_run_meta(cfg, "05_summary", {"headline": "results/EXP-002/headline.csv"})
pd.set_option("display.width", 200)
print(H[["position", "stage", "er_best_layer_val", "cos_refusal", "shuffled_cos_median", "shuffled_cos_p05", "shuffled_cos_p95",
         "shuffled_cos_std", "layers_cos_above_shuffled_p95", "cross_auroc_er_dir", "random_auroc_abs_p95"]].round(3).to_string(index=False))
