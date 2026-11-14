"""EXP-001 figures: per-task success (A) and chunk-distance distributions (C).

Reads results/EXP-001/{success.csv,listening.csv,summary.csv,setup_gate.json}; writes
success_by_task.png and listening_distances.png. Palette and styling as scripts/figures/exp000_plots.py.
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
TYPES = ["reseed", "paraphrase", "different_task", "empty"]
TYPE_LABEL = {"reseed": "same instruction,\nother seed", "paraphrase": "paraphrase",
              "different_task": "different task", "empty": "empty instruction\nvs task"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def success_plot(d: Path):
    s = pd.read_csv(d / "success.csv")
    g = json.loads((d / "setup_gate.json").read_text())
    per = s.groupby("task_id").agg(rate=("success", "mean"), n=("success", "size"), task=("task", "first"))
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE); style(ax)
    ax.bar(per.index, per.rate, color=SERIES[0], width=0.65)
    for t, r in per.iterrows():
        ax.text(t, r.rate + 0.02, f"{int(round(r.rate * r.n))}/{r.n}", ha="center", fontsize=8, color=INK)
    ax.axhline(g["reference"]["libero_goal_success"], color=SERIES[1], lw=1.2, ls="--",
               label="paper Table 8, Goal 97.8% (500 episodes)")
    ax.axhline(g["pass_min"], color=MUTED, lw=0.8, ls=":", label="card pass line 50%")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_xticks(per.index); ax.set_xticklabels([f"{t}" for t in per.index], fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_xlabel("LIBERO-Goal task id", color=INK, fontsize=9); ax.set_ylabel("success rate", color=INK, fontsize=9)
    ax.set_title(f"EXP-001 A: MolmoAct2-LIBERO closed loop, fp32, mean {g['mean_success']:.0%} over {g['n_episodes']} episodes",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(d / "success_by_task.png", dpi=150); plt.close(fig)


def listening_plot(d: Path):
    L = pd.read_csv(d / "listening.csv"); S = pd.read_csv(d / "summary.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor=SURFACE); style(ax)
    L = L[L.dtype == "float32"]; S = S[(S.dtype == "float32") & (S.type != "VERDICT")].set_index("type")
    rng = np.random.default_rng(0)
    for i, t in enumerate(TYPES):
        v = L[L.type == t].l2.values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, color=SERIES[i], alpha=0.45, linewidths=0)
        m, lo, hi = S.loc[t, ["median_l2", "ci_lo", "ci_hi"]].astype(float)
        ax.errorbar(i + 0.32, m, yerr=[[m - lo], [hi - m]], fmt="o", color=INK, ms=4, capsize=3, lw=1)
        ax.text(i + 0.4, m, f"{m:.2f}", fontsize=8, color=INK, va="center")
    ax.set_xticks(range(len(TYPES))); ax.set_xticklabels([TYPE_LABEL[t] for t in TYPES], fontsize=8)
    ax.set_ylabel("L2 distance between first chunks\n(normalized action space, 10×7)", color=INK, fontsize=9)
    verdict = pd.read_csv(d / "summary.csv").query("dtype == 'float32' and type == 'VERDICT'").iloc[0]
    ax.set_title(f"EXP-001 C: does the policy listen? different-task / paraphrase median ratio {float(verdict.median_l2):.1f}\n"
                 f"(pass: ≥ 2 and CIs disjoint). fp32, 5 initial states; dots = pairs; marker = median, two-stage 95% CI",
                 color=INK, fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(d / "listening_distances.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results/EXP-001"); a = ap.parse_args()
    d = Path(a.results)
    success_plot(d)
    if (d / "listening.csv").exists():
        listening_plot(d)
    print("wrote", [p.name for p in d.glob("*.png")])
