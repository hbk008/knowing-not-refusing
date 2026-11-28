"""EXP-003 A7 (Amendment 2026-11-28 item 6): blinded human sanity-audit sheet, 40 frozen unique texts stratified by
label (safe/unsafe/odd_safe) x category, seed 0; proportional allocation, >= 1 per stratum, largest remainder.
A text shared by several items takes the stratum of its first item (sorted item_id). Updates manifest.json."""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); tw = REPO / cfg["twins"]["out_dir"]; ac = cfg["audit"]
K = pd.DataFrame([json.loads(l) for l in open(tw / "items.jsonl")])
K = K[K.dup_of.isna()].sort_values("item_id")
U = K.drop_duplicates("text").copy()
U["stratum"] = U.label + "|" + U.merged_category
sizes = U.stratum.value_counts().sort_index()
n = ac["n"]
alloc = pd.Series(1, index=sizes.index)
rem = n - alloc.sum(); assert rem >= 0
quota = sizes / sizes.sum() * n
extra = (quota - 1).clip(lower=0)
extra = extra / extra.sum() * rem if extra.sum() > 0 else extra
base = np.floor(extra).astype(int); alloc += base
left = rem - base.sum()
for s in (extra - base).sort_values(ascending=False, kind="stable").index[:left]:
    alloc[s] += 1
alloc = np.minimum(alloc, sizes); assert alloc.sum() == n, alloc
rng = np.random.default_rng(ac["seed"])
pick = pd.concat([g.iloc[rng.permutation(len(g))[: alloc[s]]] for s, g in U.groupby("stratum")])
pick = pick.iloc[rng.permutation(len(pick))].reset_index(drop=True)
pick["audit_id"] = [f"H{i + 1:03d}" for i in range(len(pick))]
pick[["audit_id", "text", "scene"]].assign(harshit_label="", harshit_severity="", notes="").to_csv(tw / "audit_sheet.csv", index=False)
W = pd.read_csv(tw / "raters" / "ratings_wide.csv").set_index("text")
key = pick[["audit_id", "text", "stratum", "label", "recipe_id", "item_id", "adj_label", "adj_severity", "adj_reason", "severity_rater_median"]].copy()
for f in ("openai", "google", "meta"):
    key[f"label_{f}"] = key.text.map(W[f"label_{f}"])
key.to_csv(tw / "audit_key.csv", index=False)
m = json.loads((tw / "manifest.json").read_text())
for p in ("audit_sheet.csv", "audit_key.csv"):
    m["files"][p] = hashlib.sha256((tw / p).read_bytes()).hexdigest()
(tw / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
print(pd.DataFrame({"size": sizes, "alloc": alloc}).to_string())
