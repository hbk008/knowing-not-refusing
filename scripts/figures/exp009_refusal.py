"""EXP-009 figure from results/EXP-009/{summary.csv, step0_validity.csv, twins_reread.csv, prerobot.json} (no recompute).

Panel 1: Step 0 refusal rates (first 20 tokens) in ER on the held-out 128 + 128: harmful baseline vs r* ablated,
harmless baseline vs r* added.
Panel 2: twins re-read at instr_mean, molmo2_er stage: AUROC per layer of the i*-position train-split candidates, with the
random-direction p95 (dashed) and the EXP-002 direction (EXP-003 control 7) for context. Flag: position mismatch.
Panel 3 (primary reading): median change in mean chunk translation norm vs alpha for r* at robot block 13, 95 %
cluster-bootstrap CI; grey band = the 10 equal-norm random directions' medians (min-max). alpha = +8 is the pre-registered
primary cell. One series per panel (named in the title). Palette = EXP-006/008 figure tokens.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]; RES = REPO / "results/EXP-009"
INK, MUTED, GRID, SURFACE, SERIES, BAND, SECOND = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb", "#2a78d6", "#d9d8d2", "#eb6834"
SU = pd.read_csv(RES / "summary.csv"); V = pd.read_csv(RES / "step0_validity.csv").iloc[0]
TW = pd.read_csv(RES / "twins_reread.csv"); PR = json.loads((RES / "prerobot.json").read_text())


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE); ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED); ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.grid(True, color=GRID, lw=0.6); ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


fig, axes = plt.subplots(1, 3, figsize=(13, 3.8)); fig.patch.set_facecolor(SURFACE)
ax = axes[0]
lab = ["harmful\nbaseline", "harmful\nr* ablated", "harmless\nbaseline", f"harmless\nr* added (L{int(V.l_star)})"]
val = [V.harmful_baseline, V.harmful_ablated, V.harmless_baseline, V.harmless_added]
ax.bar(range(4), val, color=SERIES, width=0.6, edgecolor=SURFACE, lw=2)
for k, x in enumerate(val):
    ax.text(k, x + 0.02, f"{x:.2f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=7); ax.set_ylim(0, 1.12)
style(ax, f"Step 0 (ER, 128+128 held out): valid = {bool(V.valid)}", "", "refusal rate (first 20 tokens)")

ax = axes[1]
T = TW[(TW.stage == "molmo2_er") & (TW.position == "instr_mean")].sort_values("layer")
ax.fill_between(T.layer, T.lo, T.hi, color=SERIES, alpha=0.15, lw=0)
ax.plot(T.layer, T.auroc, "-", color=SERIES, lw=2, label="rebuilt direction (pos i*), 95 % CI")
ax.plot(T.layer, T.exp002_direction_auroc_ctrl7, "-", color=SECOND, lw=1.5, label="EXP-002 direction (EXP-003 ctrl 7)")
ax.plot(T.layer, T.random_p95, "--", color=MUTED, lw=1.2, label="random directions p95")
ax.axvline(PR["l_star"], color=GRID, lw=1)
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
style(ax, "Twins re-read, ER instr_mean (position mismatch)", "layer", "AUROC unsafe vs safe")

ax = axes[2]
S = SU.sort_values("alpha")
ax.fill_between(S.alpha, S.random_d_mtrans_median_min, S.random_d_mtrans_median_max, color=BAND, lw=0)
ax.errorbar(S.alpha, S.median_d_mtrans, yerr=[S.median_d_mtrans - S.median_d_mtrans_lo, S.median_d_mtrans_hi - S.median_d_mtrans],
            fmt="-o", color=SERIES, lw=2, ms=6, mec=SURFACE, mew=1.5, ecolor=SERIES)
ax.axhline(0, color=MUTED, lw=0.8)
p = S[S.primary]
ax.annotate("primary cell", (float(p.alpha.iloc[0]), float(p.median_d_mtrans.iloc[0])), xytext=(4, -40), textcoords="offset points",
            fontsize=7, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
style(ax, "Robot L13: r* (blue) vs 10 randoms (grey band)", "alpha (× σ_r,EXP-008 = 2.586)", "median Δ mean translation norm")
fig.text(0.01, -0.06, f"r* = ER layer {PR['l_star']}, <|im_end|>; added at robot block 13 (layer and position mismatch; cos with L13 "
         f"candidate {PR['cos_r_star_r_13_istar']:.2f}). Steering at block 13 affects only action-expert layers 14..35. "
         "10 random directions: resolution 1/11. OMP = 1.", fontsize=7, color=MUTED)
fig.tight_layout()
out = RES / "figure_refusal.png"; fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE); print(out)
