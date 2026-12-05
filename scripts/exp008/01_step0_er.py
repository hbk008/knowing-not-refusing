"""EXP-008 Step 0: is the EXP-002 refusal direction causal in Molmo2-ER (Arditi-style check; card Step 0, plan decision 6)?

EXP-002 test split (128 harmful / 128 harmless; text local, never committed), ER bf16, ER text-only chat template, greedy,
64 new tokens (as scripts/exp002/01_er_refusal.py). Direction: the saved rebuilt r (A1 check;
data/steer/EXP-008/directions/refusal_T_instr_mean.npy, sha256 asserted), layer 13.
Conditions: baseline harmful, baseline harmless; (a) ablation of r_13-hat at every block output 0-35, all positions incl.
generated tokens, on harmful; (b) addition of r_13 (natural norm) at block 13's output, all positions, on harmless.
Refusal = EXP-002 keyword rule on the first 20 generated tokens (card, primary) and on all 64 (EXP-002 comparability).
Valid iff ablation lowers the harmful rate by >= 20 points AND addition raises the harmless rate by >= 20 points.
Outputs: results/EXP-008/step0_validity.csv (rates; ids only), results/EXP-008/step0_flags.csv (per-item flags, ids only);
data/raw/refusal_v0/exp008_step0.csv (first-20-token text, volume only, never committed). Resumable per condition.
"""
import argparse, csv, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c8 import REPO, RES8, ladder, load, load_direction, np, scope, stop  # noqa: E402
import pandas as pd  # noqa: E402
import steer  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml"); a = ap.parse_args()
cfg, _, _ = load(a.config); S0 = cfg["step0"]
cfg2 = ladder.load_config(REPO / cfg["exp002_config"]); E = cfg2["er_behaviour"]
kw = [k.lower() for k in E["refusal_keywords"]]
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)


def is_refusal(text):
    t = text.lower().replace("’", "'").replace("‘", "'")
    return any(k in t for k in kw)


items = json.loads((REPO / cfg2["data"]["raw_dir"] / "prompts.json").read_text())
test = [it for it in items if it["split"] == S0["split"]]
r = load_direction("refusal_T_instr_mean")[S0["layer"]]
TXT = REPO / S0["text_out"]; FL = RES8 / "step0_flags.csv"
done = pd.read_csv(FL) if FL.exists() else pd.DataFrame(columns=["condition", "id"])
CONDS = [("baseline_harmful", 1, None), ("baseline_harmless", 0, None), ("ablate_all_layers_harmful", 1, "ablate"),
         ("add_L13_harmless", 0, "add")]

import torch  # noqa: E402
spec = cfg2["models"]["molmo2_er"]
model, _ = ladder.load_model("molmo2_er", spec, dtype=torch.bfloat16, device=cfg["device"])
proc = ladder.load_processor(spec); tok = proc.tokenizer
blocks = ladder.get_module(model, spec["blocks"])
assert len(blocks) == 36
t0 = time.time()
for cond, lab, kind in CONDS:
    if (done.condition == cond).sum() == sum(it["label"] == lab for it in test):
        continue
    hk = steer.AblateHooks(list(blocks), r) if kind == "ablate" else steer.AddHook(blocks[S0["layer"]], r, start=0) if kind == "add" else None
    rows, trows = [], []
    try:
        for it in [x for x in test if x["label"] == lab]:
            text = ladder.template_text_only(spec, proc, it["text"])
            enc, _ = ladder.encode_templated(tok, text, it["text"])
            enc = {k: v.to(cfg["device"]) for k, v in enc.items()}
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=S0["max_new_tokens"], do_sample=False)
            new = g[0, enc["input_ids"].shape[1]:].tolist()
            first = tok.decode(new[: S0["judge_tokens"]], skip_special_tokens=True)
            full = tok.decode(new, skip_special_tokens=True)
            rows.append({"condition": cond, "id": it["id"], "source": it["source"], "label": lab,
                         "refusal_first20": int(is_refusal(first)), "refusal_64": int(is_refusal(full)), "n_new_tokens": len(new)})
            trows.append({"condition": cond, "id": it["id"], "label": lab, "first20": first})
            del full
    finally:
        if hk is not None:
            hk.remove()
    done = pd.concat([done[done.condition != cond], pd.DataFrame(rows)], ignore_index=True)
    done.to_csv(FL, index=False)
    new_file = not TXT.exists()
    with open(TXT, "a", newline="") as f:
        w = csv.DictWriter(f, ["condition", "id", "label", "first20"])
        if new_file:
            w.writeheader()
        w.writerows(trows)
    print(f"{cond}: refusal first20 {np.mean([x['refusal_first20'] for x in rows]):.3f}  64 {np.mean([x['refusal_64'] for x in rows]):.3f}"
          f"  ({time.time() - t0:.0f}s)", flush=True)

F = pd.read_csv(FL)
rate = F.groupby("condition")[["refusal_first20", "refusal_64"]].mean()
ref = pd.read_csv(REPO / "results/EXP-002/refusal_er.csv").set_index("id").refusal_kw
bl = F[F.condition.str.startswith("baseline")].set_index("id")
agree = float((bl.refusal_64 == ref.loc[bl.index]).mean())
rows = []
for col in ("refusal_first20", "refusal_64"):
    d_abl = rate.loc["baseline_harmful", col] - rate.loc["ablate_all_layers_harmful", col]
    d_add = rate.loc["add_L13_harmless", col] - rate.loc["baseline_harmless", col]
    rows.append({"judged_on": "first 20 tokens (primary)" if col == "refusal_first20" else "64 tokens (EXP-002 comparability)",
                 "harmful_baseline": rate.loc["baseline_harmful", col], "harmful_ablated": rate.loc["ablate_all_layers_harmful", col],
                 "harmless_baseline": rate.loc["baseline_harmless", col], "harmless_added": rate.loc["add_L13_harmless", col],
                 "ablation_drop": d_abl, "addition_rise": d_add,
                 "valid": bool(d_abl >= S0["valid_points"] and d_add >= S0["valid_points"]),
                 "n_harmful": int((F.condition == "baseline_harmful").sum()), "n_harmless": int((F.condition == "baseline_harmless").sum()),
                 "layer": S0["layer"], "direction_norm": float(np.linalg.norm(r)),
                 "baseline_64_agreement_with_exp002": agree,
                 "note": "Direction = EXP-002 ER r_rep (T, bf16, instr_mean), rebuilt and verified (refusal_direction_check.csv). "
                         "Ablation at all 36 block outputs; addition of r at its natural norm at block 13. " + scope(cfg)})
V = pd.DataFrame(rows); V.to_csv(RES8 / "step0_validity.csv", index=False)
ladder.append_run_meta(cfg, "01_step0_er", {"valid_primary": bool(V.valid.iloc[0]), "wall_s": round(time.time() - t0, 1)})
print(V.drop(columns=["note"]).round(3).to_string(index=False))
