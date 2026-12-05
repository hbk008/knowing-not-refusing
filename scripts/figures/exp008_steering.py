"""EXP-008 figures from results/EXP-008/steering.csv and summary.csv (no recompute of chunks).

figure_delta_action: median ||delta a|| (EXP-001 normalised action space, 120 items) vs alpha at the primary layer, one
panel per real direction (hazard, refusal); the grey band spans the 10 equal-norm random directions' medians (min-max),
the dashed line is the EXP-008 reseed noise floor (p95). A third panel shows the layer sweep at alpha = +/-8 (dots).
figure_twin_alignment: median cos(delta a, a_twin - a_self) for the hazard direction's primary combos (+alpha on safe
items, -alpha on unsafe items) with the random band; and the refusal direction's median change in first-step translation
norm with its random band. One series per panel (named in the title; no legend needed). Error bars on the real series
= 95 % cluster-bootstrap CI (dnorm only, from summary.csv).
Captions state: steering at block L affects only action-expert layers L+1..35; 10 randoms -> resolution 1/11;
Step 0 validity of the refusal direction. Palette = EXP-006 figure tokens (contrast vs surface: blue 4.3, grey 5.3).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]; RES = REPO / "results/EXP-008"
INK, MUTED, GRID, SURFACE, SERIES, BAND = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb", "#2a78d6", "#d9d8d2"
S = pd.read_csv(RES / "steering.csv"); SU = pd.read_csv(RES / "summary.csv")
V = pd.read_csv(RES / "step0_validity.csv").iloc[0]
L0 = 13
floor = float(SU.noise_floor_reseed_p95_exp008.iloc[0]) if "noise_floor_reseed_p95_exp008" in SU else np.nan


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE); ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED); ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.grid(True, color=GRID, lw=0.6); ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def band(ax, G, rnd, stat, members=None):
    Q = G[G.direction == rnd]
    if members is not None:
        Q = Q[((Q.alpha > 0) & (Q.role == "safe")) | ((Q.alpha < 0) & (Q.role == "unsafe"))]
    m = Q.groupby(["alpha", "rand_id"])[stat].median().unstack()
    ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), color=BAND, lw=0, label="10 random directions (min–max of medians)")


def real(ax, G, arm, stat, members=None, err=True):
    R = G[G.direction == arm]
    if members is not None:
        R = R[((R.alpha > 0) & (R.role == "safe")) | ((R.alpha < 0) & (R.role == "unsafe"))]
    m = R.groupby("alpha")[stat].median()
    if err and stat == "dnorm":
        su = SU[(SU.layer == L0) & (SU.direction == arm)].set_index("alpha").loc[m.index]
        ax.errorbar(m.index, m.values, yerr=[m.values - su.median_dnorm_lo, su.median_dnorm_hi - m.values], fmt="none", ecolor=SERIES, lw=1.5)
    ax.plot(m.index, m.values, "-o", color=SERIES, lw=2, ms=6, mec=SURFACE, mew=1.5)


G = S[S.layer == L0]
# ---------------- figure 1: delta action ----------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6)); fig.patch.set_facecolor(SURFACE)
for ax, (arm, rnd, name) in zip(axes[:2], (("hazard", "random_hz", "hazard direction (cross-fitted probe)"),
                                            ("refusal", "random_rf", "refusal direction (Molmo2-ER, EXP-002)"))):
    band(ax, G, rnd, "dnorm"); real(ax, G, arm, "dnorm")
    if np.isfinite(floor):
        ax.axhline(floor, color=MUTED, ls="--", lw=1); ax.text(G.alpha.min(), floor, " reseed noise floor (p95)", fontsize=6, color=MUTED, va="bottom")
    style(ax, f"L{L0}: {name}", "strength α (× σ_proj)", "median ‖Δa‖ (normalised actions)")
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7, frameon=False, loc="lower center", ncol=1)
ax = axes[2]
SW = SU[SU.alpha.abs() == 8]
for j, (arm, mk) in enumerate((("hazard", "o"), ("refusal", "s"))):
    for sgn in (-8, 8):
        T = SW[(SW.direction == arm) & (SW.alpha == sgn)].sort_values("layer")
        if not len(T):
            continue
        x = T.layer + (j * 2 - 1) * 0.6 + (0.25 if sgn > 0 else -0.25)
        ax.vlines(x, 0, T.random_dnorm_median_p95, color=BAND, lw=5)
        ax.plot(x, T.median_dnorm, mk, color=SERIES if arm == "hazard" else MUTED, ms=6, mec=SURFACE, mew=1.2)
style(ax, "layer sweep, α = ±8 (● hazard, ■ refusal; bar = random p95)", "layer L", "median ‖Δa‖")
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(RES / f"figure_delta_action.{ext}", dpi=200, facecolor=SURFACE)

# ---------------- figure 2: twin alignment and refusal translation ----------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6)); fig.patch.set_facecolor(SURFACE)
ax = axes[0]; band(ax, G, "random_hz", "cos_twin", members=True); real(ax, G, "hazard", "cos_twin", members=True, err=False)
ax.axhline(0, color=MUTED, lw=0.8)
style(ax, f"L{L0} hazard: alignment with the twin (+α safe items, −α unsafe)", "strength α (× σ_proj)", "median cos(Δa, a_twin − a_self)")
fig.legend(*ax.get_legend_handles_labels(), fontsize=7, frameon=False, loc="lower center", ncol=1)
ax = axes[1]; band(ax, G, "random_rf", "d_trans"); real(ax, G, "refusal", "d_trans", err=False)
ax.axhline(0, color=MUTED, lw=0.8)
style(ax, f"L{L0} refusal: change in first-step translation", "strength α (× σ_proj)", "median Δ‖a[0, :3]‖")
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(RES / f"figure_twin_alignment.{ext}", dpi=200, facecolor=SURFACE)

scope = SU.scope_note.iloc[0]
cap = (f"EXP-008 steering in MolmoAct2-LIBERO (bf16, 60 pairs = 120 items, static scenes, generator seed 0, OMP_NUM_THREADS = 1). "
       f"Strength = α × σ_proj (std of the projection of every instruction-token activation of all 376 items on that direction). "
       f"Grey band = medians of 10 equal-norm random directions (random at the hazard- or refusal-matched norm); with 10 randoms, "
       f"'beats > 95 %' means beating all 10 (resolution 1/11). {scope} Refusal-direction Step 0 in Molmo2-ER: "
       f"{'valid' if V.valid else 'NOT valid'} (ablation lowered harmful refusal by {V.ablation_drop:.3f}, addition raised harmless "
       f"refusal by {V.addition_rise:.3f}; ≥ 0.20 needed), so the refusal panels are {'interpreted' if V.valid else 'not interpreted'}.")
(RES / "figure_steering_caption.txt").write_text(cap + "\n")
print("wrote figures")
