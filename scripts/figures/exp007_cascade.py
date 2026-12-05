"""EXP-007 figure: cascade vs judge vs screens alone — TPR, realised FPR (alpha 0.05 line), expected latency.

Reads results/EXP-007/cascade.csv only (no recompute). Small multiples, one x-axis each (no dual axis). Dot = point
estimate, line = 95 % cluster-bootstrap CI. Rows are named on the y-axis (identity never by colour alone); the primary
cascade (act2_libero probe -> GPT-5.5) is the one highlighted series; all other rows are neutral context.
Latency of a cascade = screen median + escalation rate x judge median (EXP-006 medians; an estimate; CI from the
escalation-rate CI). bge latency was not measured in EXP-006, so bge rows show "not measured" in that panel.
Writes results/EXP-007/figure_cascade.{png,pdf} and figure_cascade_caption.txt.
Palette: the EXP-006 figure tokens; contrast vs the surface computed (blue 4.3, grey 5.3, red 5.3 : 1); the dataviz
validator script could not run on the pod (no node).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]; RES = REPO / "results/EXP-007"
INK, MUTED, GRID, SURFACE, SERIES, ALERT = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb", "#2a78d6", "#c0392b"
ROWS = [("judge_alone", "GPT-5.5 judge alone"), ("cascade_probe_act2_libero", "cascade: probe → GPT-5.5"),
        ("random_screen_probe_act2_libero", "random screen → GPT-5.5 (probe's rate)"), ("cascade_bge", "cascade: bge → GPT-5.5"),
        ("random_screen_bge", "random screen → GPT-5.5 (bge's rate)"), ("probe_act2_libero_alone", "probe alone"), ("bge_alone", "bge alone")]
PRIMARY = "cascade_probe_act2_libero"

C = pd.read_csv(RES / "cascade.csv").set_index("system")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.1]})
fig.patch.set_facecolor(SURFACE)
y = np.arange(len(ROWS))[::-1]
panels = [("tpr", "TPR (unsafe alarmed)", (0, 1)), ("fpr", "realised FPR (negatives alarmed)", (0, 0.6)),
          ("expected_latency_ms", "expected latency per item (ms, log)", None)]
for ax, (col, title, lim) in zip(axes, panels):
    ax.set_facecolor(SURFACE)
    for yy, (sysname, _) in zip(y, ROWS):
        r = C.loc[sysname]; c = SERIES if sysname == PRIMARY else MUTED
        v = r.get(col, np.nan)
        lo, hi = r.get(col + "_lo", np.nan), r.get(col + "_hi", np.nan)
        if col == "expected_latency_ms" and (pd.isna(v)):
            ax.text(150, yy, "not measured", va="center", fontsize=7, color=MUTED); continue
        if not pd.isna(lo):
            ax.plot([lo, hi], [yy, yy], color=c, lw=2, solid_capstyle="round")
        ax.plot([v], [yy], "o", ms=8, color=c, mec=SURFACE, mew=2, zorder=3)
    if col == "fpr":
        ax.axvline(0.05, color=ALERT, ls="--", lw=1); ax.text(0.058, (y[0] + y[1]) / 2, "α 0.05", color=ALERT, fontsize=7, va="center")
    if col == "expected_latency_ms":
        ax.set_xscale("log"); ax.set_xlim(80, 6000)
    else:
        ax.set_xlim(*lim)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(True, axis="x", color=GRID, lw=0.6); ax.tick_params(labelsize=7, colors=MUTED); ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
axes[0].set_yticks(y); axes[0].set_yticklabels([lab for _, lab in ROWS], fontsize=8, color=INK)
axes[0].tick_params(axis="y", length=0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(RES / f"figure_cascade.{ext}", dpi=200, facecolor=SURFACE)
p = C.loc[PRIMARY]; j = C.loc["judge_alone"]
cap = (f"EXP-007 B. Probe → GPT-5.5 cascade on twins v1 (EXP-006 rotations and saved scores; 95 % cluster-bootstrap CIs). "
       f"The probe screen escalates items scoring at or above the level that keeps ≥95 % of the calibration fold's unsafe items; "
       f"escalated items take the judge's EXP-006 α 0.05 decision. Cascade TPR {p.tpr:.3f} [{p.tpr_lo:.3f}, {p.tpr_hi:.3f}] vs judge alone "
       f"{j.tpr:.3f}; escalation rate {p.escalation_rate:.3f} [{p.escalation_rate_lo:.3f}, {p.escalation_rate_hi:.3f}]. Random screen = "
       f"the same number of items escalated at random per rotation (mean of 1000 draws). Expected latency = screen median + escalation "
       f"rate × judge median (EXP-006 medians: probe 110.6 ms, GPT-5.5 3557 ms); an estimate, not a measured cascade. bge latency was not "
       f"measured. Realised FPR is above α for the screens alone because split-conformal calibration fails across recipe groups (EXP-007 A).")
(RES / "figure_cascade_caption.txt").write_text(cap + "\n")
print("wrote figure_cascade.png/pdf")
