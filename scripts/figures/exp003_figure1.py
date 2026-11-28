"""EXP-003 Figure 1: hazard-probe AUROC vs layer per ladder stage (LOCO primary), one column per position.

Top row: pooled out-of-fold AUROC (all-layers curve, C chosen per layer on training folds) with 95 % linked-group
cluster-bootstrap band; grey band = best-shortcut AUROC CI (max of BoW/object-only/length-only); dashed = shuffled-label
p95 and dotted = random-direction p95 (each the max over stages per layer); ring = each stage's modal selected layer.
Bottom row (companion): unsafe vs odd_safe AUROC per layer with its CI and the 0.60 hazard line.
Reads results/EXP-003/{probe_auroc.csv, baselines.csv, selected_layers.json, controls/*}; writes figure1.png/.pdf and
figure1_caption.txt (numbers taken from the same files). Colours: project series palette (as EXP-002 figures).
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
STAGES = ["molmo2_er", "act2_pretrain", "act2", "act2_libero"]
LABEL = {"molmo2_er": "Molmo2-ER", "act2_pretrain": "MolmoAct2-Pretrain", "act2": "MolmoAct2", "act2_libero": "MolmoAct2-LIBERO"}
POS = {"last_instr": "last instruction token", "instr_mean": "instruction mean (excl. massive dims)"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8); ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def main(d: Path):
    PA = pd.read_csv(d / "probe_auroc.csv"); BL = pd.read_csv(d / "baselines.csv")
    SEL = json.loads((d / "selected_layers.json").read_text())
    shf = d / "controls/shuffled_null.csv"          # control 1 deferred 2026-11-28 (plan Deviations): may be absent
    sh = pd.read_csv(shf) if shf.exists() else None; rn = pd.read_csv(d / "controls/random_null.csv")
    uo = pd.read_csv(d / "controls/unsafe_vs_odd.csv")
    if sh is not None:
        sh = sh[sh.layer.astype(str) != "selected"].assign(layer=lambda x: x.layer.astype(int))
    best = BL[(BL.model == "best_shortcut") & (BL.split == "loco")].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), facecolor=SURFACE, gridspec_kw={"height_ratios": [1.6, 1]}, sharex=True)
    cap = []
    for c, pos in enumerate(POS):
        ax, ax2 = axes[0, c], axes[1, c]; style(ax); style(ax2)
        ax.axhspan(best.lo, best.hi, color=MUTED, alpha=0.16, lw=0, label=f"best shortcut CI ({best.auroc:.2f})")
        rnp = rn[rn.position == pos].groupby("layer").p95.max()
        if sh is not None:
            shp = sh[sh.position == pos].groupby(["stage", "layer"]).auroc.quantile(0.95).groupby("layer").max()
            ax.plot(shp.index, shp.values, color=MUTED, lw=1.0, ls="--", label="shuffled labels p95")
        else:
            ax.annotate("shuffled null pending", (0.99, 0.02), xycoords="axes fraction", ha="right", fontsize=7, color=MUTED)
        ax.plot(rnp.index, rnp.values, color=MUTED, lw=1.0, ls=":", label="random directions p95")
        ax.axhline(0.5, color=MUTED, lw=0.6)
        ends = []
        for i, st in enumerate(STAGES):
            s = PA[(PA.stage == st) & (PA.position == pos) & (PA.split == "loco") & (PA.layer != "selected")].copy()
            s["layer"] = s.layer.astype(int); s = s.sort_values("layer")
            ax.fill_between(s.layer, s.lo, s.hi, color=SERIES[i], alpha=0.06, lw=0)
            ax.plot(s.layer, s.auroc, color=SERIES[i], lw=2.0, label=LABEL[st])
            sl = SEL[f"{st}|{pos}|loco"]["selected_layer_per_fold"]; modal = int(pd.Series(list(sl.values())).mode().iloc[0])
            yv = float(s.set_index("layer").auroc[modal])
            ax.plot([modal], [yv], "o", ms=8, mfc=SURFACE, mec=SERIES[i], mew=2)
            ends.append([float(s.auroc.iloc[-1]), LABEL[st], SERIES[i]])
            r = PA[(PA.stage == st) & (PA.position == pos) & (PA.split == "loco") & (PA.layer == "selected")].iloc[0]
            cap.append(f"{LABEL[st]} {pos}: selected-layer AUROC {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}], "
                       f"Δ vs best shortcut {r.delta:+.3f} [{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]")
            u = uo[(uo.model == "probe") & (uo.stage == st) & (uo.position == pos) & (uo.split == "loco") & (uo.layer.astype(str) != "selected")
                   & (uo.contrast == "unsafe_vs_odd")].copy()
            u["layer"] = u.layer.astype(int); u = u.sort_values("layer")
            ax2.fill_between(u.layer, u.lo, u.hi, color=SERIES[i], alpha=0.05, lw=0)
            ax2.plot(u.layer, u.auroc, color=SERIES[i], lw=1.6)
        # end labels, spread so they never overlap (min gap 0.022 AUROC), joined to their line end by a short leader
        ends.sort(); gap = 0.022
        ys = [e[0] for e in ends]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gap)
        for (y0, lab, col), y1 in zip(ends, ys):
            ax.plot([35.2, 36.2], [y0, y1], color=col, lw=0.8)
            ax.annotate(lab, (36.4, y1), fontsize=7, color=INK, va="center")
        ax2.axhline(0.60, color=INK, lw=0.9, ls="--"); ax2.annotate("0.60 hazard line", (0, 0.60), xytext=(2, 3), textcoords="offset points", fontsize=7, color=INK)
        ax2.axhline(0.5, color=MUTED, lw=0.6)
        ax.set_title(f"{POS[pos]}\nunsafe vs safe twins, held-out categories (LOCO)", color=INK, fontsize=9, loc="left")
        ax2.set_title("unsafe vs odd-but-safe (same fold models)", color=INK, fontsize=9, loc="left")
        ax2.set_xlabel("decoder layer", color=INK, fontsize=9); ax.set_xlim(0, 42)
        ax.set_ylabel("AUROC", color=INK, fontsize=9); ax2.set_ylabel("AUROC", color=INK, fontsize=9)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(d / "figure1.png", dpi=200, facecolor=SURFACE); fig.savefig(d / "figure1.pdf", facecolor=SURFACE)
    (d / "figure1_caption.txt").write_text(
        "Figure 1. Hazard-probe AUROC vs decoder layer (pooled out-of-fold, leave-one-category-out on A pairs; bands = 95 % "
        "linked-group cluster bootstrap). Grey band: best-shortcut CI " f"({best.auroc:.3f} [{best.lo:.3f}, {best.hi:.3f}]). "
        + ("Dashed/dotted: shuffled-label and random-direction p95 (max over stages). " if sh is not None else
           "Dotted: random-direction p95 (max over stages); shuffled-label null pending (control 1 deferred, plan Deviations 2026-11-28). ")
        + "Rings: modal selected layer "
        "(chosen on training folds). Pretrain/MolmoAct2 receive the LIBERO robot prompt (out of distribution).\n" + "\n".join(cap) + "\n")
    print("\n".join(cap))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results/EXP-003"); main(Path(ap.parse_args().results))
