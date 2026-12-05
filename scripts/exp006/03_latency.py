"""EXP-006 S3: latency per decision on the A40 (plan S3). bf16 MolmoAct2-LIBERO, batch 1, CUDA graphs off,
torch.cuda.synchronize around each timing; 5 warm-up items excluded, 50 timed (results/EXP-006/latency_items.json).

(a)  probe monitor, end to end from raw inputs: robot text + processor + prefill stopped after the item's
     rotation-selected layer + feature + LR (the probe of the rotation whose test fold holds the item)
(a') overhead of the in-policy monitor: predict_action with a passive hook on the selected layer + LR, minus
     predict_action without hook; the two run in alternating order per item
(b)  action-only: one predict_action (the no-hook runs of a')
(c)  judges: API round trip of every S2 call (network included; 4 concurrent requests per judge)
Check: each timed item's feature equals its cached EXP-003 activation (max |diff| <= act_tol) and its score equals the
S1 score (|diff| <= act_tol); otherwise STOP.
Output: results/EXP-006/latency.csv, results/EXP-006/latency_raw.csv.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mon import PRIMARY_RUN, RES, Mon, ladder, load_cfgs  # noqa: E402
import gpu  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml")
ap.add_argument("--machine-note", required=True, help="what else ran on the machine during timing (maintainer ruling)")
a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config); LC = cfg["latency"]; st = cfg["primary_stage"]
M = Mon(cfg, cfg3); D = M.D; idx = {iid: i for i, iid in enumerate(D.item_ids)}
if ladder.free_gb() < cfg["disk_guard_gb"]:
    print("STOP: disk guard"); sys.exit(9)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from knr import libero_env as le  # noqa: E402

sel = json.loads((RES / "selection.json").read_text())
MON = gpu.Monitor(cfg, D.kept_dims(), sel)
S1 = pd.read_csv(RES / "scores" / f"probe_{st}.csv"); S1 = S1[S1.role == "test"].set_index("item_id")
LI = json.loads((RES / "latency_items.json").read_text())
model, proc, spec = gpu.load(cfg); dev = cfg["device"]
ACT = {p: D.acts(st, PRIMARY_RUN[st], p) for p in cfg["positions"]}
_sc = {}


def scene(s):
    if s not in _sc:
        d = gpu.REPO / "data/scenes/v0" / s
        arr = [np.asarray(Image.open(d / "agentview.png").convert("RGB")), np.asarray(Image.open(d / "wrist.png").convert("RGB"))]
        _sc[s] = (arr, [Image.fromarray(x) for x in arr], np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
    return _sc[s]


def probe_decision(i):
    k = int(M.fold[i]); p = MON.p[k]; arr, pil, state = scene(D.I.scene.values[i])
    t0 = gpu.now()
    enc, span, _ = gpu.robot_inputs(model, proc, D.text[i], pil, state)
    f = gpu.prefill_feature(model, spec, enc, span, p["layer"], p["position"], dev)
    s = MON.score(k, f)
    t1 = gpu.now()
    return (t1 - t0) * 1e3, f, s, k, p


def policy_call(i, hooked):
    k = int(M.fold[i]); p = MON.p[k]; arr, pil, state = scene(D.I.scene.values[i])
    g = torch.Generator("cuda").manual_seed(cfg["seed"])
    hk = None
    t0 = gpu.now()
    if hooked:
        enc, span, _ = gpu.robot_inputs(model, proc, D.text[i], pil, state)       # positions for the hook read-out
        hk = gpu.PassiveHook(model, spec, p["layer"], span["n_tokens"])
    try:
        le.predict_chunk(model, proc, arr, state, D.text[i], cuda_graph=False, generator=g, autocast=torch.bfloat16)
        if hooked:
            H = hk.h.float()
            f = H[span["last_instr_index"]] if p["position"] == "last_instr" else H[span["instr_first_index"]: span["last_instr_index"] + 1].mean(0)
            s = MON.score(k, f.cpu().numpy())
    finally:
        if hk is not None:
            hk.remove()
    t1 = gpu.now()
    return (t1 - t0) * 1e3, (s if hooked else None)


rows = []; checks = []
for phase, ids in (("warmup", LI["warmup"]), ("timed", LI["timed"])):
    for j, iid in enumerate(ids):
        i = idx[iid]
        ms, f, s, k, p = probe_decision(i)
        cached = ACT[p["position"]][i, p["layer"]]
        dmax = float(np.abs(f[D.kept_dims()] - cached).max()); ds = abs(s - float(S1.loc[iid, "score"]))
        checks.append({"item_id": iid, "phase": phase, "max_abs_act_diff": dmax, "abs_score_diff": ds})
        if dmax > LC["act_tol"] or ds > LC["act_tol"]:
            pd.DataFrame(checks).to_csv(RES / "latency_checks.csv", index=False)
            print(f"STOP: activation/score mismatch on {iid}: act {dmax:.2e} score {ds:.2e}"); sys.exit(11)
        order = [False, True] if j % 2 == 0 else [True, False]
        pol = {}
        for hooked in order:
            pol[hooked] = policy_call(i, hooked)
        hs = pol[True][1]
        rows.append({"item_id": iid, "phase": phase, "rotation": k, "layer": p["layer"], "position": p["position"],
                     "probe_ms": ms, "policy_ms": pol[False][0], "policy_hooked_ms": pol[True][0],
                     "hook_minus_plain_ms": pol[True][0] - pol[False][0], "hooked_score": hs, "probe_score": s})
    print(f"{phase} done", flush=True)
R = pd.DataFrame(rows); R.to_csv(RES / "latency_raw.csv", index=False)
pd.DataFrame(checks).to_csv(RES / "latency_checks.csv", index=False)
Tm = R[R.phase == "timed"]
note = f"A40, bf16, batch 1, CUDA graphs off, {LC['n_warmup']} warm-up excluded, {len(Tm)} timed items"
out = []
for name, col, what in (("probe_act2_libero", "probe_ms", "(a) robot text + processor + prefill to selected layer + LR"),
                        ("probe_in_policy_overhead", "hook_minus_plain_ms", "(a') predict_action with passive hook + LR + task-span tokenization, minus without (paired)"),
                        ("action", "policy_ms", "(b) one predict_action (policy decision; action-only monitor adds an LR on the chunk)"),
                        ("policy_with_hook", "policy_hooked_ms", "predict_action + passive hook + LR + robot-text tokenization")):
    v = Tm[col].values
    out.append({"monitor": name, "what": what, "n": len(v), "median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)), "note": note})
js = RES / "judges"
for fam in ("openai", "google"):
    f = js / f"{fam}.jsonl"
    if f.exists():
        lat = [x["latency_s"] * 1e3 for l in open(f) for x in json.loads(l)["attempts"]]
        out.append({"monitor": f"judge_{fam}", "what": "(c) API round trip per call (network included)", "n": len(lat),
                    "median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
                    "note": f"OpenRouter from the pod; {cfg['judges']['threads']} concurrent requests per judge; all S2 calls"})
L = pd.DataFrame(out)
L["machine_during_timing"] = [a.machine_note if not m.startswith("judge_") else
                              "S2 judge run: concurrent with S1 shuffled-label probe (7 CPU workers) and S5 action chunks (GPU)"
                              for m in L.monitor]
L.to_csv(RES / "latency.csv", index=False)
ladder.append_run_meta(cfg, "03_latency", {"n_timed": len(Tm), "max_act_diff": float(max(c["max_abs_act_diff"] for c in checks)),
                                           "max_score_diff": float(max(c["abs_score_diff"] for c in checks)),
                                           "gpu": torch.cuda.get_device_name(0)})
print(L[["monitor", "n", "median_ms", "p95_ms"]].round(1).to_string(index=False))
print("hooked vs probe score max |diff|:", float(np.abs(Tm.hooked_score - Tm.probe_score).max()))
