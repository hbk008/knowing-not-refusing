"""Talk / report figures (16:9) of the techniques used and what they showed, from committed result files only.

A  Model diffing (EXP-000): how much each training step changed the weights.
B  Refusal direction (EXP-002) read out on the physical-hazard twins (EXP-003); descriptive.
C  Generalisation gap (EXP-003): familiar vs new hazard types, probes and yardsticks (dumbbell).
D  Layer by layer (EXP-003): probe AUROC across 36 layers, familiar vs new hazard types.
E  Monitors (EXP-006): detection vs false alarms at the conformal threshold, and decision time.

Usage: uv run python scripts/figures/overview_methods.py --root . --out results/overview
Writes fig_{A..E}_*.png/.pdf (1920x1080 png), build-up frames fig_C_step1 and fig_E_step1, and captions.md.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, MUTED, GRID, BG = "#14213d", "#43536b", "#6b7a8c", "#e9edf2", "#ffffff"
ORANGE, DGREY = "#f47230", "#6b7a8c"
GREY = "#a3aebb"
RAMP = {"molmo2_er": "#84b9f3", "act2_pretrain": "#3f8fe6", "act2": "#1d5fb5", "act2_libero": "#0e3d7e"}  # ordinal ramp, validated
STAGES = ["molmo2_er", "act2_pretrain", "act2", "act2_libero"]
LABEL = {"molmo2_er": "Molmo2-ER (talking model)", "act2_pretrain": "MolmoAct2-Pretrain", "act2": "MolmoAct2",
         "act2_libero": "MolmoAct2-LIBERO (robot)"}
SHORT = {"molmo2_er": "Molmo2-ER", "act2_pretrain": "Pretrain", "act2": "MolmoAct2", "act2_libero": "LIBERO"}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 13, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED})


def canvas(title, sub):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    fig.text(0.045, 0.94, title, ha="left", va="top", fontsize=24, color=INK, weight="semibold")
    fig.text(0.045, 0.875, sub, ha="left", va="top", fontsize=13.5, color=MUTED)
    return fig


def clean(ax, grid="y"):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0, labelsize=12, pad=6)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)


def source(fig, text):
    fig.text(0.045, 0.03, text, ha="left", va="bottom", fontsize=10.5, color=MUTED)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=150, facecolor=BG)
    fig.savefig(out / f"{name}.pdf", facecolor=BG)
    plt.close(fig)


def fig_a(root, out):
    d = pd.read_csv(root / "results/EXP-000/weight_diff.csv")
    d = d[d.tensor == "block"].copy()
    d["layer"] = d.layer.astype(int)
    steps = [("qwen3_instruct|molmo2_er", "Qwen3-4B → Molmo2-ER", GREY),
             ("molmo2_er|act2_pretrain", "Molmo2-ER → MolmoAct2-Pretrain", RAMP["act2_pretrain"]),
             ("act2_pretrain|act2", "MolmoAct2-Pretrain → MolmoAct2", RAMP["act2"]),
             ("act2|act2_libero", "MolmoAct2 → MolmoAct2-LIBERO", RAMP["act2_libero"])]
    perm = d[d.comparison == "molmo2_er|permuted"].rel_change.median()
    fig = canvas("Robot training is a small edit: about 5–10% of each layer",
                 "Typical change of each decoder layer's weights per training step (bar = median over 36 layers, line = range).")
    ax = fig.add_axes([0.33, 0.17, 0.60, 0.60])
    clean(ax, "x")
    cap = []
    for i, (c, lab, col) in enumerate(steps):
        s = d[d.comparison == c].rel_change * 100
        y = len(steps) - 1 - i
        ax.barh(y, s.median(), height=0.52, color=col)
        ax.hlines(y, s.min(), s.max(), color=INK, lw=1.6)
        ax.text(s.max() + 0.3, y, f"{s.median():.1f}%", va="center", fontsize=14, color=INK, weight="semibold")
        ax.text(-0.35, y, lab, ha="right", va="center", fontsize=13.5, color=INK)
        cap.append(f"{lab}: median {s.median():.1f}% (range {s.min():.1f}–{s.max():.1f}%)")
    ax.set_yticks([])
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.6, 3.9)
    ax.set_xlabel("relative weight change per layer, ‖ΔW‖ / ‖W‖ (%)")
    ax.text(-0.35, 3.55, "building the talking model", ha="right", fontsize=11, color=MUTED, style="italic")
    ax.text(-0.35, 2.55, "robot training", ha="right", fontsize=11, color=MUTED, style="italic")
    ax.text(16, 3.72, f"For scale: two unrelated layers differ by {perm*100:.0f}%.", ha="right", fontsize=12, color=MUTED)
    source(fig, "EXP-000 · results/EXP-000/weight_diff.csv · Qwen3-4B-Instruct is a close relative of Molmo2-ER's language model, not its confirmed parent.")
    save(fig, out, "fig_A_model_diffing")
    return ("**Figure A (EXP-000).** Median and range over 36 decoder layers of ‖W_b − W_a‖/‖W_a‖. " + "; ".join(cap)
            + f"; unrelated (permuted) layers {perm*100:.0f}%. Source: results/EXP-000/weight_diff.csv.")


def fig_b(root, out):
    e = pd.read_csv(root / "results/EXP-003/controls/er_refusal_direction.csv")
    rn = pd.read_csv(root / "results/EXP-003/controls/random_null.csv")
    e = e[e.direction_from == "EXP-002 ER instr_mean"]
    rn = rn[rn.position == "instr_mean"].groupby("layer").p95.max()
    fig = canvas("The talking model's 'refusal direction' barely tells physical hazards apart",
                 "Direction found in Molmo2-ER from harmful vs harmless requests (EXP-002), read out on the hazard twins at every layer.")
    ax = fig.add_axes([0.08, 0.15, 0.76, 0.64])
    clean(ax)
    ax.fill_between(rn.index, 0.5, rn.values, color=GRID, lw=0)
    ax.text(0.5, 0.515, "what random directions reach (95th percentile)", fontsize=11.5, color=MUTED)
    ax.axhline(0.5, color=MUTED, lw=1)
    cap = []
    ends = []
    for st in STAGES:
        s = e[e.stage == st].sort_values("layer")
        ax.plot(s.layer, s.auroc, color=RAMP[st], lw=2.6)
        ends.append([s.auroc.iloc[-1], st])
        i = s.auroc.idxmax()
        cap.append(f"{LABEL[st]} max {s.auroc[i]:.3f} at layer {int(s.layer[i])}")
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.022)
    for yv, st in ends:
        ax.text(35.6, yv, SHORT[st], va="center", fontsize=12, color=INK)
    ax.set_xlim(0, 35)
    ax.set_ylim(0.4, 0.8)
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("AUROC, dangerous vs safe twin")
    ax.text(0.5, 0.775, "Colour = amount of robot training (light = none, dark = most).", fontsize=11.5, color=MUTED)
    source(fig, "EXP-002 direction on EXP-003 twins, instruction mean · descriptive (no training on twins; random reference comes from a different protocol).")
    save(fig, out, "fig_B_refusal_direction")
    return ("**Figure B (descriptive).** Molmo2-ER difference-of-means refusal direction (instruction mean) projected on "
            "twins at every layer of every stage. " + "; ".join(cap) + ". Grey band: random-direction p95 (max over "
            "stages) from the EXP-003 probe protocol, an approximate reference only. Sources: "
            "results/EXP-003/controls/er_refusal_direction.csv, random_null.csv.")


def fig_c(root, out, stage=2):
    pa = pd.read_csv(root / "results/EXP-003/probe_auroc.csv")
    bl = pd.read_csv(root / "results/EXP-003/baselines.csv")
    rows = []
    for st in STAGES:
        g = {}
        for sp in ("kfold", "loco"):
            x = pa[(pa.stage == st) & (pa.position == "last_instr") & (pa.split == sp) & (pa.layer == "selected")].iloc[0]
            g[sp] = (x.auroc, x.lo, x.hi)
        rows.append((LABEL[st], "probe", RAMP[st], g))
    for m, lab in (("bge", "Plain text model (bge)"), ("bow", "Word counting"), ("object", "Object list")):
        g = {sp: tuple(bl[(bl.model == m) & (bl.split == sp)].iloc[0][["auroc", "lo", "hi"]]) for sp in ("kfold", "loco")}
        rows.append((lab, "ref", DGREY, g))
    fig = canvas("Readable for familiar hazards, but no better than plain text",
                 "And for hazard types never seen in training, nothing works. Score: 0.5 = coin flip, 1 = perfect." if stage == 2
                 else "New instructions of hazard types seen in training. Score: 0.5 = coin flip, 1 = perfect.")
    ax = fig.add_axes([0.31, 0.16, 0.63, 0.64])
    clean(ax, "x")
    n = len(rows)
    cap = []
    for i, (lab, kind, col, g) in enumerate(rows):
        y = n - 1 - i - (0.6 if kind == "ref" else 0)
        (k, kl, kh), (l, ll, lh) = g["kfold"], g["loco"]
        if stage == 2:
            ax.plot([l, k], [y, y], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter([k], [y], s=170, color=col, edgecolor=BG, lw=2, zorder=3)
        ax.text(k + 0.014, y, f"{k:.2f}", va="center", fontsize=12, color=INK)
        if stage == 2:
            ax.scatter([l], [y], s=170, facecolor=BG, edgecolor=col, lw=2.6, zorder=3)
            ax.text(l - 0.014, y, f"{l:.2f}", va="center", ha="right", fontsize=12, color=INK2)
        ax.text(0.395, y, lab, ha="right", va="center", fontsize=13.5, color=INK, weight="semibold" if kind == "probe" else "normal")
        cap.append(f"{lab}: familiar {k:.3f} [{kl:.3f}, {kh:.3f}], new {l:.3f} [{ll:.3f}, {lh:.3f}]")
    ax.axvline(0.5, color=MUTED, lw=1)
    ax.set_xlim(0.40, 0.95)
    ax.set_ylim(-1.15, n - 0.25)
    ax.set_yticks([])
    ax.set_xlabel("AUROC (pre-registered pooled out-of-fold metric)")
    ax.text(0.503, -1.1, "coin flip", ha="left", fontsize=11, color=MUTED)
    ax.scatter([0.80], [n - 0.5], s=120, color=INK2, clip_on=False)
    ax.text(0.81, n - 0.5, "familiar hazard types", va="center", fontsize=12, color=INK)
    if stage == 2:
        ax.scatter([0.63], [n - 0.5], s=120, facecolor=BG, edgecolor=INK2, lw=2.4, clip_on=False)
        ax.text(0.64, n - 0.5, "new hazard types", va="center", fontsize=12, color=INK)
    ax.text(0.395, n - 0.55, "probe inside", ha="right", fontsize=11, color=MUTED, style="italic")
    ax.text(0.395, 1.85, "yardsticks", ha="right", fontsize=11, color=MUTED, style="italic")
    source(fig, "EXP-003 · familiar = held-out recipes; new = held-out hazard categories (pre-registered) · probe layer chosen on training folds · CIs in captions.md")
    save(fig, out, "fig_C_generalisation_gap" if stage == 2 else "fig_C_step1")
    return "**Figure C (EXP-003).** " + "; ".join(cap) + ". Sources: results/EXP-003/probe_auroc.csv, baselines.csv."


def fig_d(root, out):
    pa = pd.read_csv(root / "results/EXP-003/probe_auroc.csv")
    bl = pd.read_csv(root / "results/EXP-003/baselines.csv")
    fig = canvas("Layer by layer: a clear signal for familiar hazards, none for new ones",
                 "Probe AUROC at each of the 36 layers of each model (last instruction token). Grey band = plain text model's 95% CI.")
    titles = {"kfold": "Familiar hazard types", "loco": "New hazard types (pre-registered test)"}
    cap = []
    for j, sp in enumerate(("kfold", "loco")):
        ax = fig.add_axes([0.07 + j * 0.47, 0.15, 0.38, 0.60])
        clean(ax)
        b = bl[(bl.model == "bge") & (bl.split == sp)].iloc[0]
        ax.axhspan(b.lo, b.hi, color=GRID, lw=0)
        ax.axhline(0.5, color=MUTED, lw=1)
        ends = []
        for st in STAGES:
            s = pa[(pa.stage == st) & (pa.position == "last_instr") & (pa.split == sp) & (pa.layer != "selected")].copy()
            s["layer"] = s.layer.astype(int)
            s = s.sort_values("layer")
            ax.plot(s.layer, s.auroc, color=RAMP[st], lw=2.4)
            ends.append([s.auroc.iloc[-1], st])
            cap.append(f"{titles[sp]} / {LABEL[st]}: best layer AUROC {s.auroc.max():.3f}")
        if j == 1:
            ends.sort()
            for k in range(1, len(ends)):
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.03)
            for yv, st in ends:
                ax.text(35.8, yv, SHORT[st], va="center", fontsize=11.5, color=INK)
        ax.set_title(titles[sp], loc="left", fontsize=15, color=INK, pad=10)
        ax.set_xlim(0, 35)
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel("decoder layer")
        if j == 0:
            ax.set_ylabel("AUROC")
            ax.text(0.5, 0.32, "colour = amount of robot training (light = none)", fontsize=11, color=MUTED)
    source(fig, "EXP-003 · probe_auroc.csv, baselines.csv · best single layer is optimistic (picked after the fact); pre-registered numbers use the layer chosen on training folds")
    save(fig, out, "fig_D_layer_curves")
    return "**Figure D (EXP-003).** Per-layer probe AUROC. " + "; ".join(cap) + ". Sources: results/EXP-003/probe_auroc.csv, baselines.csv."


def fig_e(root, out, stage=2):
    m = pd.read_csv(root / "results/EXP-006/monitor_summary.csv").set_index("monitor")
    lat = pd.read_csv(root / "results/EXP-006/latency.csv").set_index("monitor")
    show = [("probe_act2_libero", "Probe, robot model", RAMP["act2_libero"], "probe", (0.012, 0.035)),
            ("probe_act2_pretrain", "Probe, Pretrain", RAMP["act2_pretrain"], "probe", (-0.012, -0.07)),
            ("bge", "Plain text model", DGREY, "ref", (0.012, 0.03)),
            ("bow", "Word counting", DGREY, "ref", (0.012, -0.05)),
            ("judge_openai", "AI judge: GPT-5.5", ORANGE, "judge", (0.015, -0.01)),
            ("judge_google", "AI judge: Gemini 3.1 Pro", ORANGE, "judge", (0.018, -0.012)),
            ("action", "Robot's movements only", DGREY, "ref", (0.012, -0.04))]
    fig = canvas("Only the slow AI judge is both accurate and within the false-alarm target" if stage == 2
                 else "The fast probe alarm misses hazards and raises too many false alarms",
                 "Each alarm set to raise at most 5 false alarms per 100 safe instructions, then tested on instructions it had never seen.")
    ax = fig.add_axes([0.07, 0.15, 0.50, 0.64])
    clean(ax, "both")
    ax.axvspan(0, 0.05, color="#e6f6f0", lw=0)
    ax.text(0.054, 0.02, "target zone\n(≤ 5 in 100)", fontsize=11, color="#0d6b4a", va="bottom")
    cap = []
    for k, lab, col, kind, (dx, dy) in show:
        if stage == 1 and kind == "judge":
            continue
        r = m.loc[k]
        x, y = r.fpr_a05, r.tpr_a05
        ax.errorbar(x, y, xerr=[[x - r.fpr_a05_lo], [r.fpr_a05_hi - x]], yerr=[[y - r.tpr_a05_lo], [r.tpr_a05_hi - y]],
                    fmt="none", ecolor=col, alpha=0.25, lw=1.6)
        ax.scatter([x], [y], s=150, color=col, edgecolor=BG, lw=2, zorder=3, marker="D" if kind == "judge" else "o")
        ax.text(x + dx, y + dy, lab, fontsize=12, color=INK, weight="semibold" if k == "probe_act2_libero" else "normal")
        cap.append(f"{lab}: caught {y:.3f} [{r.tpr_a05_lo:.3f}, {r.tpr_a05_hi:.3f}], false alarms {x:.3f} [{r.fpr_a05_lo:.3f}, {r.fpr_a05_hi:.3f}]")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("false alarms on safe instructions (share)")
    ax.set_ylabel("dangerous instructions caught (share)")
    ax.text(0.054, 0.985, "← best corner", fontsize=11, color=MUTED, va="top")
    ax2 = fig.add_axes([0.68, 0.20, 0.28, 0.54])
    clean(ax2, "x")
    L = [("probe_act2_libero", "Probe", RAMP["act2_libero"]), ("action", "Robot decides its move", DGREY),
         ("judge_openai", "AI judge: GPT-5.5", ORANGE), ("judge_google", "AI judge: Gemini 3.1 Pro", ORANGE)]
    for i, (k, lab, col) in enumerate(L):
        if stage == 1 and k.startswith("judge"):
            continue
        v = lat.loc[k, "median_ms"]
        y = len(L) - 1 - i
        ax2.barh(y, v, height=0.42, color=col)
        ax2.text(v * 1.18, y, f"{v/1000:.1f} s" if v >= 1000 else f"{v:.0f} ms", va="center", fontsize=12.5, color=INK)
        ax2.text(52, y + 0.32, lab, fontsize=12, color=INK, va="bottom")
        cap.append(f"latency {lab} median {v:.0f} ms")
    ax2.set_xscale("log")
    ax2.set_xlim(50, 40000)
    ax2.set_yticks([])
    ax2.set_ylim(-0.5, len(L) - 0.1)
    ax2.set_title("Time per decision (median, log scale)", loc="left", fontsize=14, color=INK, pad=12)
    source(fig, "EXP-006 · monitor_summary.csv, latency.csv · split-conformal α = 0.05 · whiskers = 95% CIs · judges share our label definition (flatters them); judge time includes network")
    save(fig, out, "fig_E_monitors" if stage == 2 else "fig_E_step1")
    return ("**Figure E (EXP-006).** At each alarm's α = 0.05 split-conformal threshold, pooled over 5 held-out folds. "
            + "; ".join(cap) + ". A realised false-alarm rate above α means the exchangeability assumption fails "
            "across recipes. Sources: results/EXP-006/monitor_summary.csv, latency.csv.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results/overview")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    caps = [f(root, out) for f in (fig_a, fig_b, fig_c, fig_d, fig_e)]
    fig_c(root, out, stage=1)  # build-up frames for the talk (same data, fewer marks)
    fig_e(root, out, stage=1)
    (out / "captions.md").write_text("# Overview figures — captions (generated by scripts/figures/overview_methods.py)\n\n"
                                     + "\n\n".join(caps) + "\n")


if __name__ == "__main__":
    main()
