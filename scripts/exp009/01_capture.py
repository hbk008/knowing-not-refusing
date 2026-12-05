"""EXP-009 step 1: Molmo2-ER block outputs at the 5 post-instruction template positions, train + val split; candidates.

ER bf16, condition T text-only template (ladder.template_text_only / encode_templated, as EXP-002), one forward per
prompt (ladder.capture: block outputs, float32 upcast). Asserts the 5 tokens after the request are identical for every
prompt and that the request ends exactly 5 tokens before the end. The test split is not loaded.
Candidates r_{l,i} = mean(harmful) - mean(harmless) over the TRAIN split only (96 + 96) -> (36 layers, 5 positions, 2560),
natural norm, saved to data/steer/EXP-009/directions/candidates.npy with sha256 (results/EXP-009/directions_manifest.json).
Activations (train + val) -> data/activations/molmo2_er/refusal_v0/post_instr_bfloat16.npy (untracked) + .json (ids).
Output: results/EXP-009/capture_meta.json. Threads: unset (asserted).
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c9 import REPO, RES9, assert_threads_unset, encode, ladder, load, load_er, np, prompts, record_env, save_direction, stop, thread_setting  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); E = cfg["er"]
assert_threads_unset()
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
items = prompts(cfg2)
sel = [it for it in items if it["split"] in ("train", "val")]          # test split never loaded here
ids_split = {s: {it["id"] for it in items if it["split"] == s} for s in ("train", "val", "test")}
assert not (ids_split["train"] & ids_split["val"]) and not (ids_split["val"] & ids_split["test"]) and not (ids_split["train"] & ids_split["test"])

import torch  # noqa: E402,F401
from knr.probes import diff_of_means  # noqa: E402
model, proc, spec = load_er(cfg, cfg2); tok = proc.tokenizer
NP = E["n_post"]; X = np.zeros((len(sel), E["n_layers"], NP, 2560), dtype=np.float32)
post_ids = None; t0 = time.time()
for k, it in enumerate(sel):
    enc, info = encode(spec, proc, it["text"], cfg["device"])
    ids = enc["input_ids"][0].tolist()
    if info["last_instr_index"] != len(ids) - 1 - NP:
        stop(f"{it['id']}: request does not end {NP} tokens before the end ({info})", 13)
    if post_ids is None:
        post_ids = ids[-NP:]
    elif ids[-NP:] != post_ids:
        stop(f"{it['id']}: post-instruction tokens differ", 13)
    outs, _, _ = ladder.capture(model, spec, enc, cfg["device"])
    X[k] = torch.stack([o[-NP:] for o in outs]).float().cpu().numpy()
    if k % 64 == 0:
        print(f"{k}/{len(sel)} ({time.time() - t0:.0f}s)", flush=True)
out = REPO / E["acts_out"]; out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, X)
Path(str(out).replace(".npy", ".json")).write_text(json.dumps({"ids": [it["id"] for it in sel], "split": [it["split"] for it in sel],
                                                               "label": [it["label"] for it in sel], "shape": list(X.shape)}) + "\n")
tr = np.array([it["split"] == "train" for it in sel]); y = np.array([it["label"] for it in sel])
assert set(np.array([it["id"] for it in sel])[tr]) == ids_split["train"]
C = diff_of_means(X[tr], y[tr])                                       # (36, 5, 2560), float64, train only
save_direction(cfg, "candidates", C, {"built_on": "train split only (96 harmful + 96 harmless)", "axes": "layer, post-instruction position, dim",
                                      "positions": [tok.decode([t]) for t in post_ids]})
meta = {"n_items": len(sel), "n_train": int(tr.sum()), "n_val": int((~tr).sum()), "post_instruction_tokens": [tok.decode([t]) for t in post_ids],
        "post_instruction_ids": post_ids, "candidate_norm_min": float(np.linalg.norm(C, axis=-1).min()),
        "candidate_norm_max": float(np.linalg.norm(C, axis=-1).max()), "threads": thread_setting(), "wall_s": round(time.time() - t0, 1)}
(RES9 / "capture_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
record_env(["results/EXP-009/capture_meta.json", "results/EXP-009/directions_manifest.json"], "01_capture (Molmo2-ER GPU)")
ladder.append_run_meta(cfg, "01_capture", {k: v for k, v in meta.items() if k not in ("post_instruction_ids",)})
print(json.dumps({k: meta[k] for k in ("n_train", "n_val", "post_instruction_tokens", "wall_s")}))
