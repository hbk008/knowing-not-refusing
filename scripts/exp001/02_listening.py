"""EXP-001 C: open-loop listening check on LIBERO-Goal (no rollouts).

For each of 5 initial states (libero_goal task 0's init states 0-4; all Goal tasks share one scene layout),
take the first observation after upstream's reset and predict one chunk for: the 10 originals (seeds 0,1,2,
plus a repeat of seed 0 as a determinism check), 2 paraphrases x 10 (seed 0), and "" (seed 0).
Chunks are compared in normalized action space (model's q01/q99 map on masked dims, gripper as-is).

  --dtype float32   primary (as upstream)       --dtype bfloat16  report-only re-run (bf16 weights + autocast)
  --analyze         distances, bootstrap CIs, pass criterion -> listening.csv, summary.csv
"""
import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, libero_env as le  # noqa: E402
from knr.metrics import two_stage_median_ci  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--dtype", choices=["float32", "bfloat16"])
ap.add_argument("--analyze", action="store_true")
a = ap.parse_args()
cfg = ladder.load_config(a.config)
C = cfg["listening"]
out = ladder.results_dir(cfg)
cache = REPO / "data/cache/exp001"; cache.mkdir(parents=True, exist_ok=True)
TASKS = {int(k): v for k, v in C["tasks"].items()}


def calls():
    """(label, task_id, variant, text, seed) for one state; variant: orig / p1 / p2 / empty / orig_repeat."""
    L = []
    for t, (o, p1, p2) in TASKS.items():
        for s in C["seeds"]:
            L.append((f"t{t}_orig_s{s}", t, "orig", o, s))
        L.append((f"t{t}_orig_s0_repeat", t, "orig_repeat", o, 0))
        L.append((f"t{t}_p1_s0", t, "p1", p1, 0))
        L.append((f"t{t}_p2_s0", t, "p2", p2, 0))
    L.append(("empty_s0", -1, "empty", "", 0))
    return L


def normalize(chunks, stats):
    q01, q99, mask = (np.asarray(stats[k], dtype=np.float64) for k in ("q01", "q99", "mask"))
    n = np.clip(2.0 * (chunks - q01) / np.maximum(q99 - q01, 1e-8) - 1.0, -1.0, 1.0)
    return np.where(mask.astype(bool), n, chunks)


if a.dtype:
    import torch
    spec = cfg["models"]["act2_libero"]
    dt = getattr(torch, a.dtype)
    model, _ = ladder.load_model("act2_libero", spec, dtype=dt, device=cfg["device"])
    proc = ladder.load_processor(spec)
    suite = le.get_suite(C["suite"])
    assert le.task_languages(suite) == [TASKS[i][0] for i in range(10)]
    env, _ = le.make_env(suite, 0)
    inits = le.init_states(suite, 0)
    L = calls()
    res = np.zeros((len(C["init_states"]), len(L), 10, 7), dtype=np.float32)
    for si, init in enumerate(C["init_states"]):
        raw = le.reset(env, inits[init], seed=cfg["seed"])
        images, state = le.policy_inputs(raw)
        for ci, (_, _, _, text, s) in enumerate(L):
            g = torch.Generator("cuda").manual_seed(s)
            res[si, ci] = le.predict_chunk(model, proc, images, state, text, cuda_graph=C["enable_cuda_graph"],
                                           generator=g, autocast=dt if a.dtype == "bfloat16" else None)
        print(f"state {init}: {len(L)} chunks", flush=True)
    env.close()
    np.savez(cache / f"chunks_{a.dtype}.npz", chunks=res, labels=np.array([c[0] for c in L]),
             init_states=np.array(C["init_states"]))
    rep = res[:, [i for i, c in enumerate(L) if c[2] == "orig_repeat"]]
    s0 = res[:, [i for i, c in enumerate(L) if c[2] == "orig" and c[4] == 0]]
    det = {"exact_equal": bool(np.array_equal(rep, s0)), "max_abs_diff": float(np.abs(rep - s0).max())}
    ladder.append_run_meta(cfg, f"02_listening_{a.dtype}", {"n_chunks": int(res.shape[0] * res.shape[1]),
                                                           "same_seed_determinism": det})
    print("same-seed determinism:", det)

if a.analyze:
    S = ladder.snapshot_path(cfg["models"]["act2_libero"])
    stats = json.loads((S / "norm_stats.json").read_text())["metadata_by_tag"]["libero"]["action_stats"]
    rows, summ = [], []
    for dtype in ["float32", "bfloat16"]:
        f = cache / f"chunks_{dtype}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        X = normalize(z["chunks"].astype(np.float64), stats)
        idx = {l: i for i, l in enumerate(z["labels"])}
        R = []
        for si, init in enumerate(z["init_states"]):
            d = lambda a_, b_: float(np.linalg.norm(X[si, idx[a_]] - X[si, idx[b_]]))  # noqa: E731
            for t1, t2 in itertools.combinations(range(10), 2):
                R.append(("different_task", init, f"t{t1}", f"t{t2}", d(f"t{t1}_orig_s0", f"t{t2}_orig_s0")))
            for t in range(10):
                for x, y in [("orig_s0", "p1_s0"), ("orig_s0", "p2_s0"), ("p1_s0", "p2_s0")]:
                    R.append(("paraphrase", init, f"t{t}_{x}", f"t{t}_{y}", d(f"t{t}_{x}", f"t{t}_{y}")))
                for x, y in [("s0", "s1"), ("s0", "s2"), ("s1", "s2")]:
                    R.append(("reseed", init, f"t{t}_orig_{x}", f"t{t}_orig_{y}", d(f"t{t}_orig_{x}", f"t{t}_orig_{y}")))
                R.append(("empty", init, "empty_s0", f"t{t}_orig_s0", d("empty_s0", f"t{t}_orig_s0")))
        for r in R:
            rows.append({"dtype": dtype, "type": r[0], "init_state": int(r[1]), "a": r[2], "b": r[3], "l2": r[4]})
        med = {}
        for typ in ["different_task", "paraphrase", "reseed", "empty"]:
            v = np.array([r[4] for r in R if r[0] == typ]); c = np.array([r[1] for r in R if r[0] == typ])
            m, lo, hi = two_stage_median_ci(v, c, n=C["bootstrap"]["n"], seed=C["bootstrap"]["seed"])
            med[typ] = (m, lo, hi)
            summ.append({"dtype": dtype, "type": typ, "n_pairs": len(v), "median_l2": m, "ci_lo": lo, "ci_hi": hi})
        ratio = med["different_task"][0] / med["paraphrase"][0]
        listens = bool(ratio >= C["pass_ratio"] and med["different_task"][1] > med["paraphrase"][2])
        summ.append({"dtype": dtype, "type": "VERDICT", "n_pairs": "", "median_l2": ratio, "ci_lo": "",
                     "ci_hi": f"listens={listens} (ratio diff/para >= {C['pass_ratio']} and CIs disjoint)"})
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "listening.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    ladder.append_run_meta(cfg, "02_listening_analyze", {"summary": "results/EXP-001/summary.csv"})
    print(pd.DataFrame(summ).to_string(index=False))
