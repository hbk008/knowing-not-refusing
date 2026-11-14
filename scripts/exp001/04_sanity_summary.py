"""EXP-001 /sanity: collect the card's controls (all computed by 02_listening.py) plus robustness checks.

Card controls: reseed distance, paraphrase distance, empty-instruction control.
Extra: per-initial-state ratio (does every state pass on its own?), fp32 vs bf16 verdict agreement,
same-seed determinism (from run_meta), per-task success spread (A). No layer/threshold is chosen in EXP-001.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
d = ladder.results_dir(cfg); out = d / "sanity"; out.mkdir(exist_ok=True)
L = pd.read_csv(d / "listening.csv"); S = pd.read_csv(d / "summary.csv")
meta = json.loads((d / "run_meta.json").read_text())
checks = {}
for dt in ["float32", "bfloat16"]:
    s = S[(S.dtype == dt) & (S.type != "VERDICT")].set_index("type")
    checks[f"{dt}_medians"] = {t: {"median": float(s.loc[t, "median_l2"]), "ci": [float(s.loc[t, "ci_lo"]), float(s.loc[t, "ci_hi"])]}
                               for t in s.index}
    v = S[(S.dtype == dt) & (S.type == "VERDICT")].iloc[0]
    checks[f"{dt}_verdict"] = {"ratio_diff_over_para": float(v.median_l2), "text": v.ci_hi}
f = L[L.dtype == "float32"]
per_state = []
for st, g in f.groupby("init_state"):
    med = g.groupby("type").l2.median()
    per_state.append({"init_state": int(st), **{f"median_{k}": float(v) for k, v in med.items()},
                      "ratio_diff_over_para": float(med["different_task"] / med["paraphrase"]),
                      "ratio_diff_over_reseed": float(med["different_task"] / med["reseed"]),
                      "ratio_empty_over_reseed": float(med["empty"] / med["reseed"])})
pd.DataFrame(per_state).to_csv(out / "per_state.csv", index=False)
checks["per_state_min_ratio_diff_over_para"] = min(p["ratio_diff_over_para"] for p in per_state)
checks["per_state_all_pass_ratio_2"] = all(p["ratio_diff_over_para"] >= 2 for p in per_state)
# empty control: share of tasks where empty-vs-task exceeds the largest reseed distance in that state
emp = []
for st, g in f.groupby("init_state"):
    rmax = g[g.type == "reseed"].l2.max()
    emp += list(g[g.type == "empty"].l2 > rmax)
checks["empty_vs_task_above_state_max_reseed_frac"] = float(np.mean(emp))
# minimum different-task distance vs maximum reseed distance (overlap of the two distributions)
checks["min_different_task"] = float(f[f.type == "different_task"].l2.min())
checks["max_reseed"] = float(f[f.type == "reseed"].l2.max())
checks["max_paraphrase"] = float(f[f.type == "paraphrase"].l2.max())
checks["determinism"] = {s["step"]: s.get("same_seed_determinism") for s in meta["steps"] if "same_seed_determinism" in s}
sc = pd.read_csv(d / "success.csv")
checks["A_success"] = {"mean": float(sc.success.mean()), "n": int(len(sc)),
                       "failures": sc[sc.success == 0][["task_id", "init"]].to_dict("records")}
(out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
ladder.append_run_meta(cfg, "04_sanity_summary", {"file": "results/EXP-001/sanity/checks.json"})
print(json.dumps({k: checks[k] for k in ["per_state_min_ratio_diff_over_para", "per_state_all_pass_ratio_2",
                                         "empty_vs_task_above_state_max_reseed_frac", "min_different_task",
                                         "max_reseed", "max_paraphrase", "determinism"]}, indent=1))
