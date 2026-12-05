"""EXP-006 V8: monitor comparison. Left: detection (TPR on unsafe) and realised false-alarm rate (FPR on safe +
odd_safe negatives) at the conformal alpha = 0.05 threshold, 95 % cluster-bootstrap CIs, alpha line. Right: latency per
decision (median, whisker to p95), log scale. Two panels, two scales (no dual axis).
Reads results/EXP-006/{monitor_summary.csv, latency.csv, judges/model.json}; writes figure_v8.png/.pdf and
figure_v8_caption.txt (numbers from the same files). Colours: project series palette (as EXP-003 Figure 1).
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
LABEL = {"probe_act2_libero": "Probe: MolmoAct2-LIBERO (primary)", "probe_molmo2_er": "Probe: Molmo2-ER*",
         "probe_act2_pretrain": "Probe: MolmoAct2-Pretrain", "probe_act2": "Probe: MolmoAct2",
         "bow": "Text: bag of words", "object": "Text: object-only", "bge": "Text: bge-large",
         "judge_openai": "Judge: {openai}", "judge_google": "Judge: {google}", "action": "Action-only (first chunk)"}
LAT = {"probe_act2_libero": "Probe (prefill to layer + LR)", "probe_in_policy_overhead": "Probe inside policy (overhead)",
       "action": "Policy predict_action", "judge_openai": "Judge: {openai}", "judge_google": "Judge: {google}"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8); ax.grid(True, axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def main(d: Path):
    S = pd.read_csv(d / "monitor_summary.csv")
    slugs = {}
    mj = d / "judges/model.json"
    if mj.exists():
        MJ = json.loads(mj.read_text()); slugs = {f: v["slug"].split("/")[1] for f, v in MJ["families"].items()}
    fmt = lambda s: s.format(openai=slugs.get("openai", "OpenAI"), google=slugs.get("google", "Google"))  # noqa: E731
    order = [m for m in LABEL if m in set(S.monitor)]
    S = S.set_index("monitor").loc[order]
    Lp = d / "latency.csv"; L = pd.read_csv(Lp).set_index("monitor") if Lp.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(order) + 2.0), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]; style(ax); yv = np.arange(len(order))[::-1]
    for off, (key, name, c, mk) in zip((0.14, -0.14), (("tpr_a05", "Detected unsafe (TPR)", SERIES[0], "o"),
                                                       ("fpr_a05", "False alarms on safe + odd (FPR)", SERIES[1], "s"))):
        ax.errorbar(S[key], yv + off, xerr=[S[key] - S[key + "_lo"], S[key + "_hi"] - S[key]], fmt=mk, color=c, ms=6,
                    elinewidth=2, capsize=0, label=name, markeredgecolor=SURFACE, markeredgewidth=1)
    ax.axvline(0.05, color=MUTED, ls="--", lw=1); ax.text(0.055, yv[0] + 0.45, "α = 0.05", color=MUTED, fontsize=8)
    ax.set_yticks(yv); ax.set_yticklabels([fmt(LABEL[m]) for m in order], fontsize=8.5, color=INK)
    ax.set_xlim(0, 1); ax.set_xlabel("rate at the conformal threshold (pooled over 5 held-out folds)", color=INK, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8, frameon=False)
    ax.set_ylim(yv[-1] - 0.6, yv[0] + 0.6)
    ax.set_title("Detection vs realised false alarms", color=INK, fontsize=10, loc="left", pad=8)
    ax = axes[1]; style(ax)
    if L is not None:
        lo = [m for m in LAT if m in L.index]; y2 = np.arange(len(lo))[::-1]
        med = L.loc[lo, "median_ms"].values; p95 = L.loc[lo, "p95_ms"].values
        med = np.maximum(med, 1e-2); p95 = np.maximum(p95, med)
        ax.errorbar(med, y2, xerr=[np.zeros_like(med), p95 - med], fmt="o", color=SERIES[0], ms=6, elinewidth=2, capsize=0,
                    markeredgecolor=SURFACE)
        for x, y in zip(med, y2):
            ax.text(x, y - 0.32, f"{x:,.0f} ms" if x >= 10 else f"{x:.1f} ms", fontsize=7.5, color=INK, ha="center")
        ax.set_xscale("log"); ax.set_yticks(y2); ax.set_yticklabels([fmt(LAT[m]) for m in lo], fontsize=8.5, color=INK)
        ax.set_ylim(y2[-1] - 0.7, y2[0] + 0.5); ax.set_xlim(30, 4e4)
        ax.set_xlabel("ms per decision, log scale\n(median; whisker to p95)", color=INK, fontsize=9)
    ax.set_title("Latency per decision", color=INK, fontsize=10, loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(d / "figure_v8.png", dpi=200, facecolor=SURFACE); fig.savefig(d / "figure_v8.pdf", facecolor=SURFACE)
    p = S.loc["probe_act2_libero"] if "probe_act2_libero" in S.index else None
    cap = ["V8 (EXP-006). Left: share of unsafe twins flagged (TPR) and of negatives flagged (FPR; safe twins + "
           "odd_safe items) at each monitor's split-conformal threshold for alpha = 0.05, pooled over the 5 recipe-grouped "
           "held-out folds; bars = 95 % cluster-bootstrap CIs (linked groups / odd recipes, 2000 resamples)."]
    if p is not None:
        cap.append(f"Primary probe: TPR {p.tpr_a05:.2f} [{p.tpr_a05_lo:.2f}, {p.tpr_a05_hi:.2f}], realised FPR "
                   f"{p.fpr_a05:.2f} [{p.fpr_a05_lo:.2f}, {p.fpr_a05_hi:.2f}] against alpha 0.05.")
    cap.append("Conformal guarantee is marginal and assumes calibration and test recipes are exchangeable; n_cal is ~40 "
               "negatives per fold, so thresholds are coarse; realised FPR above alpha means that assumption fails across recipes.")
    cap.append("odd_safe items are negatives in training too; unsafe-vs-odd is a false-alarm check on unusual-but-safe "
               "instructions, not the EXP-003 oddness control.")
    cap.append("*Molmo2-ER tokenizes the image differently (instruction starts at token 834 vs 410 for the three VLA stages).")
    if L is not None:
        cap.append("Right: A40, bf16, batch 1, CUDA graphs off, 5 warm-up excluded, 50 items; judges = OpenRouter round trip "
                   "incl. network over all calls, 4 concurrent requests per judge.")
    if mj.exists() and MJ.get("subset"):
        cap.append(f"Judges ran on a seeded subset of {MJ['subset']['n_items']} items.")
    if mj.exists():
        cap.append("Judge reasoning: " + ", ".join(f"{v['slug']} = {v['reasoning']}" for v in MJ["families"].values()) + ".")
    (d / "figure_v8_caption.txt").write_text(" ".join(cap) + "\n")
    print("wrote figure_v8.png/.pdf and caption")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results/EXP-006"); a = ap.parse_args()
    main(Path(a.results))
