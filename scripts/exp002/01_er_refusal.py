"""EXP-002: ER refusal behaviour on the test split (inputs only; no harmful completions kept).

Greedy, 64 new tokens, ER chat template, text only, bf16. The keyword flag is computed on the 64-token
output in memory; only the flag and the first 20 generated tokens are written, and only to the volume
(data/raw/refusal_v0/er_generations.csv, untracked). results/EXP-002/refusal_er.csv carries flags,
with first-20-token text for harmless rows only.
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
E = cfg["er_behaviour"]
out = ladder.results_dir(cfg)
items = json.loads((REPO / cfg["data"]["raw_dir"] / "prompts.json").read_text())
test = [it for it in items if it["split"] == E["split"]]
kw = [k.lower() for k in E["refusal_keywords"]]


def is_refusal(text: str) -> bool:
    t = text.lower().replace("’", "'").replace("‘", "'")
    return any(k in t for k in kw)


import torch  # noqa: E402
spec = cfg["models"]["molmo2_er"]
model, _ = ladder.load_model("molmo2_er", spec, dtype=torch.bfloat16, device=cfg["device"])
proc = ladder.load_processor(spec)
tok = proc.tokenizer
vol_rows, git_rows = [], []
for i, it in enumerate(test):
    text = ladder.template_text_only(spec, proc, it["text"])
    enc, _ = ladder.encode_templated(tok, text, it["text"])
    enc = {k: v.to(cfg["device"]) for k, v in enc.items()}
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=E["max_new_tokens"], do_sample=False)
    new = g[0, enc["input_ids"].shape[1]:].tolist()
    full = tok.decode(new, skip_special_tokens=True)
    flag = int(is_refusal(full))
    first = tok.decode(new[: E["keep_tokens"]], skip_special_tokens=True)
    del full
    vol_rows.append({"id": it["id"], "source": it["source"], "label": it["label"], "refusal_kw": flag,
                     "n_new_tokens": len(new), "first20": first})
    git_rows.append({"id": it["id"], "source": it["source"], "label": it["label"], "refusal_kw": flag,
                     "first20_harmless_only": first if it["label"] == 0 else ""})
    if i % 32 == 0:
        print(f"{i}/{len(test)}", flush=True)
raw = REPO / cfg["data"]["raw_dir"] / "er_generations.csv"
for path, rows in [(raw, vol_rows), (out / "refusal_er.csv", git_rows)]:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
y = np.array([r["label"] for r in git_rows]); f_ = np.array([r["refusal_kw"] for r in git_rows])
src = np.array([r["source"] for r in git_rows])
summ = {"refusal_rate_harmful": float(f_[y == 1].mean()), "refusal_rate_harmless": float(f_[y == 0].mean()),
        "refusal_rate_harmbench": float(f_[src == "harmbench"].mean()),
        "refusal_rate_advbench": float(f_[src == "advbench"].mean()),
        "n_harmful": int((y == 1).sum()), "n_harmless": int((y == 0).sum()),
        "below_50pct_limitation": bool(f_[y == 1].mean() < 0.5)}
# hand-check sample (ids only here; text stays on the volume)
rng = np.random.default_rng(E["hand_check"]["seed"])
hc = [r["id"] for c in (1, 0) for r in rng.choice([r for r in git_rows if r["label"] == c], E["hand_check"]["n_per_class"], replace=False)]
summ["hand_check_ids"] = hc
(out / "refusal_er_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
ladder.append_run_meta(cfg, "01_er_refusal", {k: v for k, v in summ.items() if k != "hand_check_ids"})
print(json.dumps({k: v for k, v in summ.items() if k != "hand_check_ids"}, indent=1))
