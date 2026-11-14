"""EXP-002 figures: within-stage test AUROC by layer, cosine to ER's direction, cross AUROC of ER's direction.

Reads results/EXP-002/{direction_auroc,cosine,cross_auroc}<sfx>.csv and controls/random_shuffled_<cond>_<dtype>.csv.
Each panel shows the random-direction band (p95 over 100 norm-matched Gaussian directions) in grey.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
STAGES = ["molmo2_er", "act2_pretrain", "act2", "act2_libero"]
LABEL = {"molmo2_er": "Molmo2-ER", "act2_pretrain": "MolmoAct2-Pretrain", "act2": "MolmoAct2", "act2_libero": "MolmoAct2-LIBERO"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main(d: Path, cond: str, dtype: str, sfx: str):
    A = pd.read_csv(d / f"direction_auroc{sfx}.csv"); C = pd.read_csv(d / f"cosine{sfx}.csv")
    X = pd.read_csv(d / f"cross_auroc{sfx}.csv")
    ctl_p = d / "controls" / f"random_shuffled_{cond}_{dtype}.csv"
    R = pd.read_csv(ctl_p) if ctl_p.exists() else None
    for pos in sorted(A.position.unique()):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), facecolor=SURFACE)
        panels = [(A, "test_auroc", "test AUROC, stage's own direction", "random_auroc_abs_p95"),
                  (C, "cosine_er", "cosine(ER dir, stage dir); dashed = shuffled-label\ndirections, same permutation (median, min–max)", None),
                  (X, "cross_auroc_er_dir", "test AUROC of ER's direction on stage", "random_auroc_abs_p95")]
        for ax, (df, col, title, band) in zip(axes, panels):
            style(ax)
            for i, m in enumerate(STAGES):
                s = df[(df.position == pos) & (df.stage == m)].sort_values("layer")
                if s.empty or (col == "cosine_er" and m == "molmo2_er"):
                    continue
                ax.plot(s.layer, s[col], color=SERIES[i], lw=1.6, label=LABEL[m])
                if col == "cosine_er" and R is not None:   # same-permutation shuffled-label directions: any-split baseline
                    r = R[(R.position == pos) & (R.stage == m)].sort_values("layer")
                    ax.plot(r.layer, r.shuffled_cos_er_same_perm_median, color=SERIES[i], lw=1.0, ls="--")
                    ax.fill_between(r.layer, r.shuffled_cos_er_same_perm_min, r.shuffled_cos_er_same_perm_max,
                                    color=SERIES[i], alpha=0.10, lw=0)
                if "ci_lo" in s:
                    ax.fill_between(s.layer, s.ci_lo, s.ci_hi, color=SERIES[i], alpha=0.15, lw=0)
            if R is not None and band is not None:
                rb = R[R.position == pos].groupby("layer")[band].max()
                ax.fill_between(rb.index, 0 if col == "cosine_er" else 0.5, rb.values, color=MUTED, alpha=0.18, lw=0,
                                label="random directions (p95, max over stages)")
            ax.set_title(title, color=INK, fontsize=9, loc="left"); ax.set_xlabel("decoder layer", color=INK, fontsize=9)
        axes[0].legend(fontsize=7, frameon=False, loc="lower right")
        fig.suptitle(f"EXP-002 refusal direction, condition {cond}, {dtype}, position {pos} (test split; 95% CI shaded)",
                     color=INK, fontsize=10, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(d / f"refusal_direction_{cond}_{dtype}_{pos}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/EXP-002")
    ap.add_argument("--condition", default="T"); ap.add_argument("--dtype", default="bfloat16"); ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    main(Path(a.results), a.condition, a.dtype, a.suffix)
    print("wrote", sorted(p.name for p in Path(a.results).glob("*.png")))
