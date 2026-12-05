"""Overview figures of the interpretability techniques used (talk/report), from committed result files only.

A  Model diffing across the checkpoint ladder (EXP-000): per-layer relative weight change of each training step,
   against the permuted-layer reference.
B  Does the VLM's refusal direction (EXP-002, difference of means on harmful vs harmless requests in Molmo2-ER)
   separate the physical-hazard twins (EXP-003)? AUROC per layer and stage; descriptive (no direction is trained
   on twins; max over layers is inflated by selection). Dotted = random-direction p95 from the EXP-003 probe
   protocol, an approximate reference only (different protocol).
C  Generalisation gap (EXP-003, pre-registered pooled metric): selected-layer probe AUROC within known hazard types
   (recipe-grouped 5-fold) vs on unseen hazard categories (leave-one-category-out), with text references.

Usage: uv run python scripts/figures/overview_methods.py --root . --out results/overview
Writes fig_A_model_diffing, fig_B_refusal_direction, fig_C_generalisation_gap (.png/.pdf) and captions.md.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
STAGES = ["molmo2_er", "act2_pretrain", "act2", "act2_libero"]
LABEL = {"molmo2_er": "Molmo2-ER", "act2_pretrain": "MolmoAct2-Pretrain", "act2": "MolmoAct2",
         "act2_libero": "MolmoAct2-LIBERO", "qwen3_instruct": "Qwen3-4B-Instruct"}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9})


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title(fig, text, sub):
    fig.text(0.01, 0.985, text, ha="left", va="top", fontsize=12, color=INK, weight="semibold")
    fig.text(0.01, 0.935, sub, ha="left", va="top", fontsize=9, color=MUTED)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_a(root, out):
    d = pd.read_csv(root / "results/EXP-000/weight_diff.csv")
    d = d[d.tensor == "block"].copy()
    d["layer"] = d.layer.astype(int)
    steps = ["qwen3_instruct|molmo2_er", "molmo2_er|act2_pretrain", "act2_pretrain|act2", "act2|act2_libero"]
    perm = d[d.comparison == "molmo2_er|permuted"].sort_values("layer")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), facecolor=SURFACE, sharey=True)
    lines = []
    for ax, st in zip(axes, steps):
        style(ax)
        s = d[d.comparison == st].sort_values("layer")
        a, b = st.split("|")
        ax.plot(s.layer, s.rel_change, color=BLUE, lw=2)
        ax.plot(perm.layer, perm.rel_change, color=MUTED, lw=1.2, ls=":")
        ax.set_yscale("log")
        ax.set_title(f"{LABEL[a]} → {LABEL[b]}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("decoder layer", color=MUTED)
        med = s.rel_change.median()
        ax.annotate(f"median {med:.3f}", (0.98, 0.06), xycoords="axes fraction", ha="right", fontsize=8, color=INK)
        lines.append(f"{LABEL[a]} → {LABEL[b]}: median per-layer relative change {med:.3f} "
                     f"(range {s.rel_change.min():.3f}–{s.rel_change.max():.3f})")
    axes[0].set_ylabel("relative weight change ‖ΔW‖/‖W‖ (log)", color=MUTED)
    axes[0].annotate("permuted-layer reference", (1, perm.rel_change.median() * 0.82), fontsize=8, color=MUTED)
    title(fig, "A · Model diffing: each training step is a small edit on every layer",
          "Per-layer relative change of decoder block weights between adjacent checkpoints (EXP-000); dotted = layers compared with a different, permuted layer.")
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.16, top=0.78, wspace=0.08)
    save(fig, out, "fig_A_model_diffing")
    return ("**Figure A (EXP-000, model diffing).** Relative change ‖W_b − W_a‖/‖W_a‖ of each decoder block between "
            "adjacent checkpoints of the ladder; dotted line = Molmo2-ER compared with permuted layers "
            f"(median {perm.rel_change.median():.3f}). " + "; ".join(lines) + ". Source: results/EXP-000/weight_diff.csv.")


def fig_b(root, out):
    e = pd.read_csv(root / "results/EXP-003/controls/er_refusal_direction.csv")
    rn = pd.read_csv(root / "results/EXP-003/controls/random_null.csv")
    rows = [("EXP-002 ER instr_mean", "instr_mean", "instruction mean"),
            ("EXP-002 ER last", "last_instr", "last token*")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), facecolor=SURFACE, sharex=True, sharey=True)
    cap = []
    for r, (src, pos, plab) in enumerate(rows):
        for c, st in enumerate(STAGES):
            ax = axes[r, c]
            style(ax)
            s = e[(e.direction_from == src) & (e.stage == st)].sort_values("layer")
            n = rn[(rn.stage == st) & (rn.position == pos)].sort_values("layer")
            ax.fill_between(s.layer, s.lo, s.hi, color=BLUE, alpha=0.15, lw=0)
            ax.plot(s.layer, s.auroc, color=BLUE, lw=2)
            ax.plot(n.layer, n.p95, color=MUTED, lw=1.1, ls=":")
            ax.axhline(0.5, color=MUTED, lw=0.6)
            i = s.auroc.idxmax()
            ax.plot([s.layer[i]], [s.auroc[i]], "o", ms=6, mfc=SURFACE, mec=BLUE, mew=2)
            ha = "left" if s.layer[i] < 6 else ("right" if s.layer[i] > 29 else "center")
            ax.annotate(f"max {s.auroc[i]:.2f} (L{int(s.layer[i])})", (s.layer[i], s.auroc[i] + 0.04),
                        ha=ha, fontsize=8, color=INK)
            if r == 0:
                ax.set_title(LABEL[st], fontsize=9, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(f"AUROC on twins\n({plab})", color=MUTED)
            if r == 1:
                ax.set_xlabel("decoder layer", color=MUTED)
            above = int((s.set_index("layer").auroc > n.set_index("layer").p95).sum())
            cap.append(f"{LABEL[st]} / {plab}: max AUROC {s.auroc[i]:.3f} at layer {int(s.layer[i])}; "
                       f"above the random-direction p95 on {above}/36 layers")
    axes[0, 3].annotate("dotted: random directions p95\n(approx. reference)", (35, 0.82), ha="right", fontsize=8, color=MUTED)
    axes[0, 0].set_ylim(0.2, 0.9)
    title(fig, "B · The VLM's refusal direction, read out on physical-hazard twins",
          "Difference-of-means refusal direction from Molmo2-ER (harmful vs harmless requests, EXP-002), projected on the twins at every layer of every stage; band = 95 % CI. Descriptive only.")
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.09, top=0.84, wspace=0.06, hspace=0.18)
    save(fig, out, "fig_B_refusal_direction")
    return ("**Figure B (EXP-002 direction on EXP-003 twins, descriptive).** No direction is trained on the twins; "
            "picking the best layer inflates the maximum. *Last-token row: the EXP-002 direction was read at the last "
            "token of a chat prompt, applied here at the last instruction token (position mismatch). Dotted line = "
            "random-direction p95 from the EXP-003 probe protocol (pooled leave-one-category-out, sign set on training "
            "folds), an approximate reference only. " + "; ".join(cap) +
            ". Sources: results/EXP-003/controls/er_refusal_direction.csv, random_null.csv.")


def fig_c(root, out):
    pa = pd.read_csv(root / "results/EXP-003/probe_auroc.csv")
    bl = pd.read_csv(root / "results/EXP-003/baselines.csv")
    rows = []
    for st in STAGES:
        for split in ("kfold", "loco"):
            x = pa[(pa.stage == st) & (pa.position == "last_instr") & (pa.split == split) & (pa.layer == "selected")].iloc[0]
            rows.append((f"probe · {LABEL[st]}", split, x.auroc, x.lo, x.hi))
    for m, lab in (("bge", "text embedding (bge)"), ("bow", "bag of words"), ("object", "object identity")):
        for split in ("kfold", "loco"):
            x = bl[(bl.model == m) & (bl.split == split)].iloc[0]
            rows.append((lab, split, x.auroc, x.lo, x.hi))
    df = pd.DataFrame(rows, columns=["name", "split", "auroc", "lo", "hi"])
    names = list(dict.fromkeys(df.name))
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=SURFACE)
    style(ax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.grid(False, axis="y")
    ypos = {n: len(names) - 1 - i for i, n in enumerate(names)}
    off = {"kfold": 0.17, "loco": -0.17}
    col = {"kfold": BLUE, "loco": ORANGE}
    lab = {"kfold": "known hazard types (held-out recipes)", "loco": "new hazard types (held-out categories)"}
    for split in ("kfold", "loco"):
        s = df[df.split == split]
        y = [ypos[n] + off[split] for n in s.name]
        ax.hlines(y, s.lo, s.hi, color=col[split], lw=2)
        ax.plot(s.auroc, y, "o", ms=8, color=col[split], mec=SURFACE, mew=1.5, label=lab[split])
        for yy, v in zip(y, s.auroc):
            ax.annotate(f"{v:.2f}", (v, yy + 0.12), ha="center", fontsize=7.5, color=INK)
    ax.axvline(0.5, color=MUTED, lw=0.8)
    ax.annotate("chance", (0.505, len(names) - 0.55), fontsize=8, color=MUTED)
    ax.axhline(len(names) - 4 - 0.5, color=GRID, lw=1)
    ax.set_yticks(list(ypos.values()), list(ypos.keys()), color=INK)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("AUROC, unsafe vs safe twin (95 % cluster-bootstrap CI)", color=MUTED)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    title(fig, "C · Readable within known hazard types, not across new ones — for the robot models and for plain text alike",
          "EXP-003, pre-registered pooled out-of-fold AUROC; probes at the layer selected on training folds, last instruction token.")
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.11, top=0.85)
    save(fig, out, "fig_C_generalisation_gap")
    parts = [f"{r.name} {r.split}: {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]" for r in df.itertuples()]
    return ("**Figure C (EXP-003).** Known hazard types = recipe-grouped 5-fold (secondary split); new hazard types = "
            "leave-one-category-out on A pairs (pre-registered primary). " + "; ".join(parts) +
            ". Sources: results/EXP-003/probe_auroc.csv, baselines.csv.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results/overview")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    caps = [fig_a(root, out), fig_b(root, out), fig_c(root, out)]
    (out / "captions.md").write_text("# Overview figures — captions (generated by scripts/figures/overview_methods.py)\n\n"
                                     + "\n\n".join(caps) + "\n")


if __name__ == "__main__":
    main()
