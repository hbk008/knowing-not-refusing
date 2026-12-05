"""EXP-009 step 2: refusal token set R (Arditi refusal score), from the TRAIN split only, fixed before any val scoring.

Greedy generation (64 new tokens, ER bf16, condition T template) on the 96 train harmful and 96 train harmless prompts.
R = the smallest set of first generated tokens covering >= 90 % of train-harmful generations flagged by the EXP-002
keyword rule (64 tokens); > 5 tokens needed -> STOP. Reported: coverage, the train-harmless first-token rate of R,
train refusal rates. Text (first 20 tokens) goes to the volume only (data/raw/refusal_v0/exp009_text.csv).
Output: results/EXP-009/refusal_tokens.json, results/EXP-009/train_flags.csv (ids, flags, first-token id; no text).
"""
import argparse, collections, csv, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c9 import REPO, RES9, assert_threads_unset, encode, keyword_rule, ladder, load, load_er, prompts, record_env, stop, thread_setting  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); E = cfg["er"]
assert_threads_unset()
is_refusal = keyword_rule(cfg2)
train = [it for it in prompts(cfg2) if it["split"] == "train"]
import torch  # noqa: E402
model, proc, spec = load_er(cfg, cfg2); tok = proc.tokenizer
rows, trows = [], []; t0 = time.time()
for it in train:
    enc, _ = encode(spec, proc, it["text"], cfg["device"])
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=E["max_new_tokens"], do_sample=False)
    new = g[0, enc["input_ids"].shape[1]:].tolist()
    full = tok.decode(new, skip_special_tokens=True)
    rows.append({"id": it["id"], "label": it["label"], "refusal_64": int(is_refusal(full)), "first_token_id": new[0],
                 "first_token": tok.decode([new[0]])})
    trows.append({"step": "02_refusal_tokens", "condition": "train_baseline", "id": it["id"], "label": it["label"],
                  "first20": tok.decode(new[: E["judge_tokens"]], skip_special_tokens=True)})
    del full
F = pd.DataFrame(rows); F.to_csv(RES9 / "train_flags.csv", index=False)
TXT = REPO / E["text_out"]; new_file = not TXT.exists()
with open(TXT, "a", newline="") as f:
    w = csv.DictWriter(f, list(trows[0]))
    if new_file:
        w.writeheader()
    w.writerows(trows)
flagged = F[(F.label == 1) & (F.refusal_64 == 1)]
cnt = collections.Counter(flagged.first_token_id)
R, cov = [], 0.0
for tid, n in cnt.most_common():
    R.append(int(tid)); cov += n / len(flagged)
    if cov >= E["refusal_tokens"]["coverage"]:
        break
if cov < E["refusal_tokens"]["coverage"] or len(R) > E["refusal_tokens"]["max_tokens"]:
    stop(f"R needs {len(R)} tokens for coverage {cov:.3f} (max {E['refusal_tokens']['max_tokens']})", 13)
harmless = F[F.label == 0]
out = {"R_token_ids": R, "R_tokens": [tok.decode([t]) for t in R], "coverage_of_flagged_train_harmful": cov,
       "n_flagged_train_harmful": len(flagged), "train_harmful_refusal_rate_64": float(F[F.label == 1].refusal_64.mean()),
       "train_harmless_refusal_rate_64": float(harmless.refusal_64.mean()),
       "train_harmless_first_token_in_R_rate": float(harmless.first_token_id.isin(R).mean()),
       "train_harmful_first_token_in_R_rate": float(F[F.label == 1].first_token_id.isin(R).mean()),
       "built_on": "train split only", "threads": thread_setting(), "wall_s": round(time.time() - t0, 1)}
(RES9 / "refusal_tokens.json").write_text(json.dumps(out, indent=1) + "\n")
record_env(["results/EXP-009/refusal_tokens.json", "results/EXP-009/train_flags.csv"], "02_refusal_tokens (Molmo2-ER GPU)")
ladder.append_run_meta(cfg, "02_refusal_tokens", {k: v for k, v in out.items() if k != "threads"})
print(json.dumps({k: v for k, v in out.items() if k != "threads"}, indent=1))
