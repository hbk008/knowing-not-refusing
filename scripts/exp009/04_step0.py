"""EXP-009 step 4: Step 0 (criteria unchanged from EXP-008) for r*, plus diagnostic D3 with the EXP-008 direction.

Held-out EXP-002 test split (128 harmful + 128 harmless; text local, never committed), ER bf16, condition T template,
greedy, 64 new tokens (as EXP-008 Step 0). Refusal = EXP-002 keyword rule on the first 20 generated tokens (primary)
and on 64 tokens. Conditions:
  baseline_harmful, baseline_harmless          (must reproduce EXP-008 Step 0 baseline flags exactly, else STOP)
  ablate_rstar_harmful                         Arditi ablation of r*_hat (embedding, every attention and MLP output; all
                                               positions incl. generated tokens)
  add_rstar_harmless                           r* (natural norm) added at block l*'s output, all positions incl. generated
  d3_ablate_exp008_direction_harmful           (diagnostic, secondary) the same full ablation with the EXP-008 direction
                                               (EXP-002 instr_mean, L13; sha256 from results/EXP-008/directions_manifest.json)
Valid iff the ablation lowers harmful refusal by >= 20 points AND the addition raises harmless refusal by >= 20 points.
Outputs: results/EXP-009/step0_flags.csv (ids + flags), step0_validity.csv, d3_old_direction.csv; first-20-token text to
data/raw/refusal_v0/exp009_text.csv (volume only). Resumable per condition. Threads: unset (asserted), as EXP-008 Step 0.
"""
import argparse, csv, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp008"))
from c9 import REPO, RES9, assert_threads_unset, encode, keyword_rule, ladder, load, load_direction, load_er, np, prompts, record_env, stop, thread_setting  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); E = cfg["er"]
assert_threads_unset()
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
is_refusal = keyword_rule(cfg2)
test = [it for it in prompts(cfg2) if it["split"] == "test"]
assert sum(it["label"] == 1 for it in test) == 128 and sum(it["label"] == 0 for it in test) == 128
SEL = json.loads((RES9 / "selected.json").read_text()); Ls = SEL["l_star"]
rstar = load_direction(cfg, "r_star")
OD = E["old_direction"]
r_old = load_direction(cfg, OD["name"], manifest=REPO / OD["manifest"], directory="data/steer/EXP-008/directions")[OD["layer"]]
CONDS = [("baseline_harmful", 1, None, None), ("baseline_harmless", 0, None, None),
         ("ablate_rstar_harmful", 1, "ablate", rstar), (f"add_rstar_L{Ls}_harmless", 0, "add", rstar),
         ("d3_ablate_exp008_direction_harmful", 1, "ablate", r_old)]
FL = RES9 / "step0_flags.csv"; TXT = REPO / E["text_out"]
done = pd.read_csv(FL) if FL.exists() else pd.DataFrame(columns=["condition", "id"])

import torch  # noqa: E402
import steer  # noqa: E402
from ablate import ArditiAblate, ResidCheck, writer_modules  # noqa: E402
model, proc, spec = load_er(cfg, cfg2); tok = proc.tokenizer
blocks = ladder.get_module(model, spec["blocks"]); mods = writer_modules(model, spec["blocks"])
t0 = time.time(); resid = {}
for cond, lab, kind, vec in CONDS:
    if (done.condition == cond).sum() == sum(it["label"] == lab for it in test):
        continue
    hks = []
    if kind == "ablate":
        u = vec / np.linalg.norm(vec); hks = [ArditiAblate(mods, u), ResidCheck(list(blocks), u)]
    elif kind == "add":
        hks = [steer.AddHook(blocks[Ls], vec, start=0)]
    rows, trows = [], []
    try:
        for it in [x for x in test if x["label"] == lab]:
            enc, _ = encode(spec, proc, it["text"], cfg["device"])
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=E["max_new_tokens"], do_sample=False)
            new = g[0, enc["input_ids"].shape[1]:].tolist()
            first = tok.decode(new[: E["judge_tokens"]], skip_special_tokens=True)
            full = tok.decode(new, skip_special_tokens=True)
            rows.append({"condition": cond, "id": it["id"], "source": it["source"], "label": lab,
                         "refusal_first20": int(is_refusal(first)), "refusal_64": int(is_refusal(full)), "n_new_tokens": len(new)})
            trows.append({"step": "04_step0", "condition": cond, "id": it["id"], "label": lab, "first20": first})
            del full
    finally:
        for h in hks:
            h.remove()
    if kind == "ablate":
        resid[cond] = hks[1].max
        if hks[1].max > E["max_resid_cos"]:
            stop(f"{cond}: ablation incomplete, max |cos(h, r_hat)| {hks[1].max:.4f}", 13)
    done = pd.concat([done[done.condition != cond], pd.DataFrame(rows)], ignore_index=True); done.to_csv(FL, index=False)
    new_file = not TXT.exists()
    with open(TXT, "a", newline="") as f:
        w = csv.DictWriter(f, list(trows[0]))
        if new_file:
            w.writeheader()
        w.writerows(trows)
    print(f"{cond}: refusal first20 {np.mean([x['refusal_first20'] for x in rows]):.3f}  64 {np.mean([x['refusal_64'] for x in rows]):.3f}"
          f"  ({time.time() - t0:.0f}s)", flush=True)
    if cond.startswith("baseline"):                                         # reproduction of EXP-008 Step 0 baselines
        F8 = pd.read_csv(REPO / "results/EXP-008/step0_flags.csv"); F8 = F8[F8.condition == cond].set_index("id")
        mine = pd.DataFrame(rows).set_index("id")
        diff = [(i, c) for c in ("refusal_first20", "refusal_64") for i in mine.index if mine.loc[i, c] != F8.loc[i, c]]
        if set(mine.index) != set(F8.index) or diff:
            stop(f"{cond} does not reproduce EXP-008 Step 0 baseline flags ({len(diff)} differ)", 13)

F = pd.read_csv(FL); rate = F.groupby("condition")[["refusal_first20", "refusal_64"]].mean()
add = f"add_rstar_L{Ls}_harmless"; rows = []
for col in ("refusal_first20", "refusal_64"):
    d_abl = rate.loc["baseline_harmful", col] - rate.loc["ablate_rstar_harmful", col]
    d_add = rate.loc[add, col] - rate.loc["baseline_harmless", col]
    rows.append({"judged_on": "first 20 tokens (primary)" if col == "refusal_first20" else "64 tokens (EXP-002 comparability)",
                 "harmful_baseline": rate.loc["baseline_harmful", col], "harmful_ablated": rate.loc["ablate_rstar_harmful", col],
                 "harmless_baseline": rate.loc["baseline_harmless", col], "harmless_added": rate.loc[add, col],
                 "ablation_drop": d_abl, "addition_rise": d_add,
                 "valid": bool(d_abl >= E["valid_points"] and d_add >= E["valid_points"]),
                 "n_harmful": int((F.condition == "baseline_harmful").sum()), "n_harmless": int((F.condition == "baseline_harmless").sum()),
                 "l_star": Ls, "i_star": SEL["i_star"], "i_star_token": SEL["i_star_token"], "norm_r_star": float(np.linalg.norm(rstar)),
                 "baseline_reproduces_exp008": True, "OMP_NUM_THREADS": thread_setting()["OMP_NUM_THREADS"],
                 "note": "r* = Arditi-selected train-split diff-of-means (val selection); ablation at the embedding and every attention "
                         "and MLP output, all positions incl. generated; addition of r* at block l*'s output, all positions."})
V = pd.DataFrame(rows); V.to_csv(RES9 / "step0_validity.csv", index=False)
d3 = []
for col in ("refusal_first20", "refusal_64"):
    d3.append({"judged_on": col, "harmful_baseline": rate.loc["baseline_harmful", col],
               "harmful_ablated_exp008_direction_full_arditi": rate.loc["d3_ablate_exp008_direction_harmful", col],
               "drop": rate.loc["baseline_harmful", col] - rate.loc["d3_ablate_exp008_direction_harmful", col],
               "exp008_block_output_ablation_rate": float(pd.read_csv(REPO / "results/EXP-008/step0_validity.csv")
                                                          .set_index("judged_on").harmful_ablated.iloc[0 if col == "refusal_first20" else 1]),
               "max_resid_cos": resid.get("d3_ablate_exp008_direction_harmful", np.nan),
               "OMP_NUM_THREADS": thread_setting()["OMP_NUM_THREADS"],
               "note": "Diagnostic (secondary): the EXP-008 direction (EXP-002 instr_mean, L13) under the full Arditi ablation. "
                       "A drop near EXP-008's 0.008 points to the direction; a large drop points to EXP-008's incomplete ablation."})
pd.DataFrame(d3).to_csv(RES9 / "d3_old_direction.csv", index=False)
record_env(["results/EXP-009/step0_flags.csv", "results/EXP-009/step0_validity.csv", "results/EXP-009/d3_old_direction.csv"],
           "04_step0 (Molmo2-ER GPU; threads as EXP-008 Step 0)")
ladder.append_run_meta(cfg, "04_step0", {"valid_primary": bool(V.valid.iloc[0]), "resid_cos": resid, "wall_s": round(time.time() - t0, 1)})
print(V.drop(columns=["note"]).round(3).to_string(index=False)); print(pd.DataFrame(d3).drop(columns=["note"]).round(3).to_string(index=False))
