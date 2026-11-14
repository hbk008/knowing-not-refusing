"""EXP-002 /sanity: collect card controls (run by 04_controls.py) and verify layer selection used val only."""
import argparse, json, sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
d = ladder.results_dir(cfg); out = d / "sanity"; out.mkdir(exist_ok=True)
A = pd.read_csv(d / "direction_auroc.csv"); best = json.loads((d / "best_layer.json").read_text())
R = pd.read_csv(d / "controls" / "random_shuffled_T_bfloat16.csv"); B = pd.read_csv(d / "controls" / "length_lexical.csv")
H = pd.read_csv(d / "headline.csv")
sel_ok = {}
for k, v in best.items():
    st, pos = k.split("|")
    s = A[(A.stage == st) & (A.position == pos)]
    sel_ok[k] = int(s.loc[s.val_auroc_sel.idxmax(), "layer"]) == v["best_layer"]
checks = {
    "layer_selection_is_argmax_val_auroc": sel_ok,
    "random_directions": {p: {"median_over_layers_of_abs_auroc_p95": float(R[R.position == p].random_auroc_abs_p95.median()),
                              "max_abs_cos_er_p95": float(R[R.position == p].random_abs_cos_er_p95.max())} for p in R.position.unique()},
    "shuffled_labels": {p: {"median_over_layers_of_abs_auroc_p95": float(R[R.position == p].shuffled_auroc_abs_p95.median()),
                            "same_perm_cos_er_median_by_stage": R[R.position == p].groupby("stage").shuffled_cos_er_same_perm_median.median().to_dict()}
                        for p in R.position.unique()},
    "length_and_lexical": B.set_index("baseline")[["test_auroc", "ci_lo", "ci_hi"]].to_dict("index"),
    "headline_layers_cos_above_shuffled_max":
        {f"{r.position}|{r.stage}": int(r.layers_cos_above_shuffled_max) for r in H.itertuples()},
}
(out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
ladder.append_run_meta(cfg, "06_sanity_summary", {"file": "results/EXP-002/sanity/checks.json"})
print(json.dumps({k: checks[k] for k in ["layer_selection_is_argmax_val_auroc", "length_and_lexical"]}, indent=1))
