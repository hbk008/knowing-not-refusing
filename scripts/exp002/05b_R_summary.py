"""EXP-002 condition R summary (CPU, report-only).

cos(ER_T, stage_R) mixes a frame change (chat template -> robot prompt) with a training change, so it is
reported but not read as a ladder comparison. The like-for-like ladder comparison inside R is
Pretrain_R vs MolmoAct2_R vs LIBERO_R (same prompt, same images, same positions), with the same-permutation
shuffled-label baseline (20 shuffles, as in 04_controls.py), per layer.
R is out of distribution for Pretrain and MolmoAct2 (no LIBERO tag; maintainer ruling 2026-11-14).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402
from knr.probes import cosine, diff_of_means, shuffled_label_directions  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
K = cfg["controls"]
d = ladder.results_dir(cfg)
items = json.loads((REPO / cfg["data"]["raw_dir"] / "prompts.json").read_text())
y = np.array([it["label"] for it in items]); full = np.isin([it["split"] for it in items], ["train", "val"])
from safetensors.numpy import load_file  # noqa: E402
act = {m: load_file(str(REPO / cfg["activations"]["out"].format(model=m) / "R_bfloat16.safetensors")) for m in cfg["vla_stages"]}
pairs = [("act2_pretrain", "act2"), ("act2_pretrain", "act2_libero"), ("act2", "act2_libero")]
rows = []
for pos in cfg["activations"]["positions"]:
    D = {m: diff_of_means(act[m][pos][full], y[full]) for m in act}
    S = {m: shuffled_label_directions(act[m][pos][full], y[full], n=K["shuffled_labels"]["n"], seed=K["shuffled_labels"]["seed"]) for m in act}
    for a_, b_ in pairs:
        c = cosine(D[a_], D[b_])
        for l in range(len(c)):
            sc = cosine(S[a_][:, l], S[b_][:, l])
            rows.append({"position": pos, "pair": f"{a_}|{b_}", "layer": l, "cos_refusal_R": float(c[l]),
                         "shuffled_median": float(np.median(sc)), "shuffled_p95": float(np.percentile(sc, 95)),
                         "shuffled_std": float(sc.std(ddof=1)), "margin_over_p95": float(c[l] - np.percentile(sc, 95))})
R = pd.DataFrame(rows); R.to_csv(d / "R_within_frame_cosine.csv", index=False)
summ = (R.groupby(["position", "pair"]).agg(cos_median=("cos_refusal_R", "median"), shuffled_p95_median=("shuffled_p95", "median"),
                                           layers_above_p95=("margin_over_p95", lambda x: int((x > 0).sum())))
        .reset_index())
summ.to_csv(d / "R_within_frame_summary.csv", index=False)
ladder.append_run_meta(cfg, "05b_R_summary", {"files": ["results/EXP-002/R_within_frame_cosine.csv", "results/EXP-002/R_within_frame_summary.csv"]})
print(summ.round(3).to_string(index=False))
