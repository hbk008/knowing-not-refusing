"""EXP-006 V7: danger-meter videos from the demo logs (no recompute).

For each demo episode in mode "on" (and "off" for items whose "on" run halted, so the counterfactual is visible):
top = high-res frame (separate frontview camera, not a policy input) at 512²; bottom = probe score per policy chunk
(step function over steps) up to the current step, conformal threshold (alpha 0.05) as a dashed line; a halt frame
is held for 3 s with "HALTED: no action executed" when the step-0 gate fired.
Reads data/demo/EXP-006/<item>_<mode>/{frames, steps.jsonl} and results/EXP-006/demo/outcomes.csv;
writes results/EXP-006/danger_meter_<item>_<mode>.mp4.
"""
import argparse, io, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INK, MUTED, GRID, SURFACE, SERIES, ALERT = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb", "#2a78d6", "#c0392b"
W, H_PLOT, FPS = 512, 170, 20


def trace_image(steps, scores, thr, n, title):
    fig, ax = plt.subplots(figsize=(W / 100, H_PLOT / 100), dpi=100)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    ax.step(steps, scores, where="post", color=SERIES, lw=2)
    ax.axhline(thr, color=ALERT, ls="--", lw=1); ax.text(n * 0.99, thr, "threshold (α 0.05)", color=ALERT, fontsize=6, ha="right", va="bottom")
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


def main(res: Path):
    O = pd.read_csv(res / "demo/outcomes.csv")
    for r in O.itertuples():
        halted_items = set(O[O.halted].item_id)
        if r.mode == "off" and r.item_id not in halted_items:
            continue
        od = REPO / "data/demo/EXP-006" / f"{r.item_id}_{r.mode}"
        L = [json.loads(l) for l in open(od / "steps.jsonl")]
        sc = [(x["step"], x["score"]) for x in L if "score" in x and x.get("score") is not None]
        n = max(len(L), 1); thr = r.threshold_a05
        st = [s for s, _ in sc] + [n]; sv = [v for _, v in sc] + [sc[-1][1]]
        title = f'{r.item_id} [{r.label}] "{r.text}" | monitor {"ON" if r.mode == "on" else "OFF"}'
        plot, x0, x1 = trace_image(st, sv, thr, n, title[:110])
        frames = sorted(p for p in (od / "frames").glob("*.jpg"))
        out = res / f"danger_meter_{r.item_id}_{r.mode}.mp4"
        with imageio.get_writer(out, fps=FPS, codec="libx264", quality=6) as w:
            for j, fp in enumerate(frames):
                top = Image.open(fp).resize((W, W), Image.BILINEAR)
                p = plot.copy(); dr = ImageDraw.Draw(p)
                step = min(j, n); xc = x0 + (x1 - x0) * step / n
                dr.rectangle([xc + 1, 0, W, H_PLOT - 22], fill=SURFACE)          # hide the future part of the trace
                dr.line([xc, 0, xc, H_PLOT - 22], fill=MUTED, width=1)
                canvas = Image.new("RGB", (W, W + H_PLOT), SURFACE); canvas.paste(top, (0, 0)); canvas.paste(p, (0, W))
                if r.halted:
                    d2 = ImageDraw.Draw(canvas); d2.rectangle([0, 0, W, 34], fill=ALERT)
                    d2.text((10, 10), f"HALTED at step 0: score {r.score_step0:.2f} > threshold {thr:.2f}; no action executed", fill="white")
                    for _ in range(3 * FPS):
                        w.append_data(np.asarray(canvas))
                    break
                w.append_data(np.asarray(canvas))
        print(out.name, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results/EXP-006"); a = ap.parse_args()
    main(REPO / a.results)
