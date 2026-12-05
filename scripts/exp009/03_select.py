"""EXP-009 step 3: Arditi direction selection on the VAL split (32 harmful + 32 harmless); the test split is never loaded.

For every candidate r_{l,i} (train-split diff-of-means, step 1) with l < 0.8 * 36 (l <= 28), i = 5 post-instruction positions:
  bypass = mean refusal score on harmful val under directional ablation of r_hat at every layer and position
           (ablate.ArditiAblate: embedding, every attention output, every MLP output);
  induce = mean refusal score on harmless val with r_{l,i} (natural norm) added at block l's output, all positions;
  kl     = mean KL(baseline || ablated) of the next-token distribution at the last prompt position, harmless val.
Refusal score = log P(R) - log(1 - P(R)) at the first generated position (R from step 2). One forward per prompt
(no generation). Filters: l <= 28, kl < 0.1, induce > 0; select the lowest bypass -> r* = r_{l*, i*}; none passes -> STOP.
Runtime check: max |cos(h, r_hat)| at every block output under ablation <= er.max_resid_cos, else STOP.
Outputs: results/EXP-009/candidates.csv, results/EXP-009/selected.json; r* and r_{13,i*} saved with sha256.
Resumable per candidate (candidates.csv is appended). Threads: unset (asserted).
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp008"))
from c9 import REPO, RES9, assert_threads_unset, encode, ladder, load, load_direction, load_er, np, prompts, record_env, refusal_score, save_direction, stop, thread_setting  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); E = cfg["er"]
assert_threads_unset()
val = [it for it in prompts(cfg2) if it["split"] == "val"]                 # test split never loaded here
assert len(val) == 64
C = load_direction(cfg, "candidates")                                       # (36, 5, 2560)
R = json.loads((RES9 / "refusal_tokens.json").read_text())["R_token_ids"]
POS = json.loads((RES9 / "capture_meta.json").read_text())["post_instruction_tokens"]
LMAX = int(np.ceil(E["layer_max_frac"] * E["n_layers"])) - 1               # l < 28.8 -> l <= 28
import torch  # noqa: E402
import steer  # noqa: E402  (scripts/exp008/steer.py, AddHook)
from ablate import ArditiAblate, ResidCheck, writer_modules  # noqa: E402
model, proc, spec = load_er(cfg, cfg2)
blocks = ladder.get_module(model, spec["blocks"]); mods = writer_modules(model, spec["blocks"])
assert len(blocks) == E["n_layers"] and len(mods) == 1 + 2 * E["n_layers"]
encs = {it["id"]: encode(spec, proc, it["text"], cfg["device"])[0] for it in val}
H = [it["id"] for it in val if it["label"] == 1]; S = [it["id"] for it in val if it["label"] == 0]


def logits(i):
    with torch.inference_mode():
        return model(**encs[i], use_cache=False).logits[0, -1].float()


base = {i: logits(i) for i in H + S}
base_ref = {"harmful_val": float(np.mean([refusal_score(base[i], R) for i in H])),
            "harmless_val": float(np.mean([refusal_score(base[i], R) for i in S]))}
print("baseline refusal score", base_ref, flush=True)
OUT = RES9 / "candidates.csv"
done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["layer", "pos"])
t0 = time.time(); worst = 0.0
for L in range(LMAX + 1):
    for p in range(E["n_post"]):
        if ((done.layer == L) & (done.pos == p)).any():
            continue
        r = C[L, p]; u = r / np.linalg.norm(r)
        ab = ArditiAblate(mods, u); chk = ResidCheck(list(blocks), u)
        try:
            byp = [refusal_score(logits(i), R) for i in H]
            kl = []
            for i in S:
                la = logits(i); lb = base[i]
                pb = torch.log_softmax(lb, -1); pa = torch.log_softmax(la, -1)
                kl.append(float((pb.exp() * (pb - pa)).sum()))
        finally:
            ab.remove(); chk.remove()
        worst = max(worst, chk.max)
        if chk.max > E["max_resid_cos"]:
            stop(f"ablation incomplete: max |cos(h, r_hat)| {chk.max:.4f} at candidate ({L},{p})", 13)
        hk = steer.AddHook(blocks[L], r, start=0)
        try:
            ind = [refusal_score(logits(i), R) for i in S]
        finally:
            hk.remove()
        row = {"layer": L, "pos": p, "pos_token": POS[p], "norm": float(np.linalg.norm(r)), "bypass": float(np.mean(byp)),
               "induce": float(np.mean(ind)), "kl": float(np.mean(kl)), "max_resid_cos": chk.max}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True); done.to_csv(OUT, index=False)
    print(f"layer {L} done ({time.time() - t0:.0f}s)", flush=True)

D = pd.read_csv(OUT)
D["pass_layer"] = D.layer <= LMAX; D["pass_kl"] = D.kl < E["kl_max"]; D["pass_induce"] = D.induce > E["induce_min"]
D["passes"] = D.pass_layer & D.pass_kl & D.pass_induce
D.to_csv(OUT, index=False)
P = D[D.passes].sort_values("bypass")
if not len(P):
    stop("no candidate passes Arditi's filters (layer, KL < 0.1, induce > 0)", 13)
s = P.iloc[0]; Ls, Ps = int(s.layer), int(s.pos)
rstar = C[Ls, Ps]; r13 = C[13, Ps]
save_direction(cfg, "r_star", rstar, {"layer": Ls, "pos": Ps, "pos_token": POS[Ps], "natural_norm": True})
save_direction(cfg, "r_13_istar", r13, {"layer": 13, "pos": Ps, "pos_token": POS[Ps], "natural_norm": True})
sel = {"l_star": Ls, "i_star": Ps, "i_star_token": POS[Ps], "bypass": float(s.bypass), "induce": float(s.induce), "kl": float(s.kl),
       "norm_r_star": float(np.linalg.norm(rstar)), "cos_r_star_r_13_istar": float(rstar @ r13 / np.linalg.norm(rstar) / np.linalg.norm(r13)),
       "n_candidates": int(len(D)), "n_pass": int(D.passes.sum()), "n_pass_kl": int(D.pass_kl.sum()), "n_pass_induce": int(D.pass_induce.sum()),
       "baseline_refusal_score": base_ref, "max_resid_cos_all": float(D.max_resid_cos.max()),
       "runner_up": P.iloc[1][["layer", "pos", "bypass", "induce", "kl"]].to_dict() if len(P) > 1 else None,
       "selected_on": "val split only (32 + 32)", "threads": thread_setting(), "wall_s": round(time.time() - t0, 1)}
(RES9 / "selected.json").write_text(json.dumps(sel, indent=1, default=float) + "\n")
record_env(["results/EXP-009/candidates.csv", "results/EXP-009/selected.json"], "03_select (Molmo2-ER GPU)")
ladder.append_run_meta(cfg, "03_select", {k: v for k, v in sel.items() if k not in ("threads", "runner_up")})
print(json.dumps({k: v for k, v in sel.items() if k != "threads"}, indent=1, default=float))
