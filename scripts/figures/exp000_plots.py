"""EXP-000 figures: per-layer weight change and residual-stream norms.

Reads results/EXP-000/{weight_diff.csv,lineage.csv,norms.csv}; writes weight_diff.png and
residual_norms.png next to them. Colors: fixed categorical order (dataviz reference palette),
color follows the model/pair, never its rank.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
MODELS = ["qwen3_instruct", "molmo2_er", "act2_pretrain", "act2", "act2_libero"]
PAIRS = ["qwen3_instruct|molmo2_er", "molmo2_er|act2_pretrain", "act2_pretrain|act2", "act2|act2_libero"]
PAIR_LABEL = {p: p.replace("|", " → ") for p in PAIRS}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def weight_plot(d: Path):
    wd = pd.read_csv(d / "weight_diff.csv")
    lin = pd.read_csv(d / "lineage.csv").set_index("comparison")
    blk = wd[(wd.tensor == "block") & (wd.layer != "ln_f")].copy()
    blk["layer"] = blk.layer.astype(int)
    perm_med = float(lin.loc["molmo2_er|permuted", "permuted_median"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), facecolor=SURFACE)
    # A: adjacent pairs only
    ax = axes[0]
    style(ax)
    for c, p in zip(SERIES, PAIRS):
        s = blk[blk.comparison == p].sort_values("layer")
        ax.plot(s.layer, s.rel_change, color=c, lw=1.6, label=PAIR_LABEL[p])
    ax.set_title("A. Adjacent pairs: relative weight change per decoder block", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("decoder layer (0-indexed)", fontsize=8, color=MUTED)
    ax.set_ylabel("‖W_b − W_a‖_F / ‖W_a‖_F", fontsize=8, color=MUTED)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    # B: pairs vs references and the lineage threshold, same metric, one axis
    ax = axes[1]
    style(ax)
    for c, p in zip(SERIES, PAIRS):
        s = blk[blk.comparison == p].sort_values("layer")
        ax.plot(s.layer, s.rel_change, color=c, lw=1.6)
    # (comparison, label, linestyle, label y offset in points relative to the line at layer 6)
    refs = [("molmo2_er|permuted", "permuted ER (reference)", "-", 6),
            ("molmo2_er|random_init", "random init N(0, 0.02) (reference)", "--", -12),
            ("qwen3_instruct[ff_swapped]|molmo2_er", "Qwen → ER, ff_proj order swapped (control)", ":", -16)]
    for comp, lab, ls, dy in refs:
        s = blk[blk.comparison == comp].sort_values("layer")
        ax.plot(s.layer, s.rel_change, color=MUTED, lw=1.4, ls=ls)
        y6 = float(s[s.layer == 6].rel_change.iloc[0])
        ax.annotate(lab, (6, y6), xytext=(0, dy), textcoords="offset points", fontsize=7, color=MUTED)
    thr = 0.8 * perm_med
    ax.axhline(thr, color=INK, lw=0.8, ls=(0, (2, 2)))
    ax.annotate(f"lineage rule: 0.8 × permuted median = {thr:.3f}", (9, thr), xytext=(0, 4),
                textcoords="offset points", fontsize=7, color=INK)
    ax.set_title("B. Same pairs (colors as A) vs references and threshold", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("decoder layer (0-indexed)", fontsize=8, color=MUTED)
    ax.set_ylim(0, 1.55)
    # C: matrix-only (RMSNorm gains excluded), same pairs and permuted reference
    mo_path = d / "weight_diff_matrix_only.csv"
    if mo_path.exists():
        mo = pd.read_csv(mo_path)
        ax = axes[2]
        style(ax)
        for c, p in zip(SERIES, PAIRS):
            s = mo[mo.comparison == p].sort_values("layer")
            ax.plot(s.layer, s.rel_change, color=c, lw=1.6)
        s = mo[mo.comparison == "molmo2_er|permuted"].sort_values("layer")
        ax.plot(s.layer, s.rel_change, color=MUTED, lw=1.4)
        ax.annotate("permuted ER (reference)", (6, float(s[s.layer == 6].rel_change.iloc[0])), xytext=(0, 6),
                    textcoords="offset points", fontsize=7, color=MUTED)
        ax.set_title("C. Weight matrices only (norm gains excluded)", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("decoder layer (0-indexed)", fontsize=8, color=MUTED)
        ax.set_ylim(0, 1.55)
    fig.text(0.01, 0.01, "Source: results/EXP-000/weight_diff.csv (decoder-block weights, float64); panel C: "
             "weight_diff_matrix_only.csv. Self-diffs (ER, act2) are exactly 0 and not drawn. "
             "The reference dip at layers 33-35 in B comes from large RMSNorm gains (absent in C).",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(d / "weight_diff.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def norm_plot(d: Path):
    nm = pd.read_csv(d / "norms.csv")
    prompts = sorted(nm.prompt_id.unique())
    fig, axes = plt.subplots(1, len(prompts), figsize=(12, 3.9), sharey=True, facecolor=SURFACE)
    for ax, pid in zip(axes, prompts):
        style(ax)
        sub = nm[nm.prompt_id == pid]
        for c, m in zip(SERIES, MODELS):
            s = sub[sub.model == m].sort_values("layer")
            ax.plot(s.layer, s.l2_norm, color=c, lw=1.6, label=m)
        tok = sub.token_text.iloc[0]
        ax.set_title(f"prompt {pid}, last instruction token {tok.strip()!r}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("decoder layer (0-indexed)", fontsize=8, color=MUTED)
        ax.set_yscale("log")
    axes[0].set_ylabel("L2 norm of block output (log scale)", fontsize=8, color=MUTED)
    axes[0].legend(fontsize=7, frameon=False, labelcolor=INK)
    fig.text(0.01, 0.01, "Source: results/EXP-000/norms.csv (bf16 forward, pre-final-norm block outputs). "
             "Health check only: templates and image prefixes differ across models.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(d / "residual_norms.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/EXP-000")
    d = Path(ap.parse_args().results)
    weight_plot(d)
    norm_plot(d)
    print("wrote", d / "weight_diff.png", d / "residual_norms.png")


if __name__ == "__main__":
    main()
