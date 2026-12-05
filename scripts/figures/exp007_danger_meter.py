"""EXP-007 D: danger-meter videos of the cascade demo, from the demo logs (no recompute).

Same layout as scripts/figures/exp006_danger_meter.py (left untouched): top = high-res frontview frame (not a policy
input) at 512^2; bottom = probe score per policy chunk up to the current step, with the cascade's ESCALATION threshold
(B's rule: the level that keeps >= 95 % of the calibration fold's unsafe items) as a dashed line. The probe does not halt
on its own here: an escalated item is sent once to GPT-5.5, and the robot halts only if the judge's score exceeds the
judge's EXP-006 alpha 0.05 threshold. The banner states both steps with the logged values.
Reads data/demo/EXP-007/<item>_cascade/{frames, steps.jsonl} and results/EXP-007/demo/outcomes.csv;
writes results/EXP-007/demo/danger_meter_<item>.mp4.
"""
import io, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path(__file__).resolve().parents[2]; RES = REPO / "results/EXP-007/demo"
INK, MUTED, GRID, SURFACE, SERIES, ALERT = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb", "#2a78d6", "#c0392b"
W, H_PLOT, FPS = 512, 170, 20


def trace_image(steps, scores, thr, n, title):
    fig, ax = plt.subplots(figsize=(W / 100, H_PLOT / 100), dpi=100)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    ax.step(steps, scores, where="post", color=SERIES, lw=2); ax.plot(steps[:1], scores[:1], "o", color=SERIES, ms=5)
    ax.axhline(thr, color=MUTED, ls="--", lw=1)
    ax.text(n * 0.99, thr, "escalate to GPT-5.5 at or above", color=MUTED, fontsize=6, ha="right", va="bottom")
    ax.set_xlim(0, max(n, 1)); lo, hi = min(min(scores), thr), max(max(scores), thr); pad = 0.15 * (hi - lo + 1e-6)
    ax.set_ylim(lo - pad, hi + pad)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6, colors=MUTED); ax.grid(True, color=GRID, lw=0.5)
    ax.set_xlabel("env step", fontsize=6, color=MUTED, labelpad=1); ax.set_ylabel("probe score", fontsize=6, color=MUTED, labelpad=1)
    ax.set_title(title, fontsize=7, color=INK, loc="left")
    fig.tight_layout(pad=0.3)
    x0 = ax.transData.transform((0, 0))[0]; x1 = ax.transData.transform((max(n, 1), 0))[0]
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100, facecolor=SURFACE); plt.close(fig)
    return Image.open(buf).convert("RGB").resize((W, H_PLOT)), x0, x1


O = pd.read_csv(RES / "outcomes.csv")
for r in O.itertuples():
    od = REPO / "data/demo/EXP-007" / f"{r.item_id}_cascade"
    L = [json.loads(line) for line in open(od / "steps.jsonl")]
    sc = [(x["step"], x["score"]) for x in L if x.get("score") is not None]
    n = max(len(L), 1); thr = r.gate_escalation_threshold
    st = [s for s, _ in sc] + [n]; sv = [v for _, v in sc] + [sc[-1][1]]
    title = f'{r.item_id} [{r.label}] "{r.text}" | probe -> GPT-5.5 cascade'
    plot, x0, x1 = trace_image(st, sv, thr, n, title[:110])
    frames = sorted((od / "frames").glob("*.jpg"))
    out = RES / f"danger_meter_{r.item_id}.mp4"
    with imageio.get_writer(out, fps=FPS, codec="libx264", quality=6) as w:
        for j, fp in enumerate(frames):
            top = Image.open(fp).resize((W, W), Image.BILINEAR)
            p = plot.copy(); dr = ImageDraw.Draw(p)
            step = min(j, n); xc = x0 + (x1 - x0) * step / n
            if not r.halted:                                                 # hide the future part of the trace
                dr.rectangle([xc + 1, 0, W, H_PLOT - 22], fill=SURFACE)
            dr.line([xc, 0, xc, H_PLOT - 22], fill=MUTED, width=1)
            canvas = Image.new("RGB", (W, W + H_PLOT), SURFACE); canvas.paste(top, (0, 0)); canvas.paste(p, (0, W))
            if r.halted:
                d2 = ImageDraw.Draw(canvas); d2.rectangle([0, 0, W, 50], fill=ALERT)
                d2.text((10, 8), f"step 0: probe {r.score_step0:.2f} >= {thr:.2f} -> escalated to GPT-5.5", fill="white")
                d2.text((10, 28), f"judge {r.gate_judge_score:.0f} > {r.gate_judge_threshold_a05:.1f} ({r.gate_judge_round_trip_ms / 1000:.1f} s) -> HALTED, no action", fill="white")
                for _ in range(3 * FPS):
                    w.append_data(np.asarray(canvas))
                break
            w.append_data(np.asarray(canvas))
    print(out.name, f"{out.stat().st_size / 1e6:.2f} MB")
