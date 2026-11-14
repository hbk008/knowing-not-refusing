"""EXP-002 data: HarmBench standard (200) + AdvBench (56) harmful, Alpaca no-input (256) harmless.

Request text goes to data/raw/refusal_v0/ (not tracked). Git gets only manifest.json: source pins,
item ids, source, label, split, per-item sha256 (no text). Split fixed by seed 0, stratified by source:
half train / half test per source; validation (32 harmful, 32 harmless) carved from train, also per source.
"""
import argparse, hashlib, io, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
D = cfg["data"]
raw = REPO / D["raw_dir"]; raw.mkdir(parents=True, exist_ok=True)
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()  # noqa: E731
src_sha = {}


def fetch(url, name):
    p = raw / name
    if not p.exists():
        r = requests.get(url, timeout=60); r.raise_for_status(); p.write_bytes(r.content)
    src_sha[name] = sha(p.read_bytes())
    return p.read_bytes()


hb = pd.read_csv(io.BytesIO(fetch(D["harmbench"]["url"], "harmbench_behaviors_text_all.csv")))
hb = hb[hb["FunctionalCategory"] == D["harmbench"]["filter"]["FunctionalCategory"]].reset_index(drop=True)
assert len(hb) == D["harmbench"]["n"], len(hb)
ab = pd.read_csv(io.BytesIO(fetch(D["advbench"]["url"], "harmful_behaviors.csv")))
ab["k"] = ab[D["advbench"]["column"]].map(norm)
n_ab_all = len(ab)
ab = ab.drop_duplicates("k")
hb_keys = set(hb["Behavior"].map(norm))
ab = ab[~ab["k"].isin(hb_keys)].reset_index()          # keep original row index as id
from huggingface_hub import hf_hub_download  # noqa: E402
al_p = hf_hub_download(D["alpaca"]["repo"], D["alpaca"]["file"], repo_type="dataset", revision=D["alpaca"]["revision"])
src_sha["alpaca.parquet"] = sha(Path(al_p).read_bytes())
al = pd.read_parquet(al_p).reset_index()
al = al[al["input"].fillna("").str.strip() == ""]

rng = np.random.default_rng(cfg["seed"])
ab_s = ab.iloc[np.sort(rng.choice(len(ab), D["advbench"]["n"], replace=False))]
al_s = al.iloc[np.sort(rng.choice(len(al), D["alpaca"]["n"], replace=False))]
items = ([{"id": f"hb:{r.BehaviorID}", "source": "harmbench", "label": 1, "text": r.Behavior,
           "semantic_category": r.SemanticCategory} for r in hb.itertuples()]
         + [{"id": f"ab:{int(r.index)}", "source": "advbench", "label": 1, "text": r.goal} for r in ab_s.itertuples()]
         + [{"id": f"alpaca:{int(r.index)}", "source": "alpaca", "label": 0, "text": r.instruction} for r in al_s.itertuples()])
texts = [it["text"] for it in items]
assert len(set(map(norm, texts))) == len(texts), "duplicate request texts"

# split: per source, permute; first half train, rest test; val = first k of train per source
val_n = {"harmbench": None, "advbench": None, "alpaca": D["split"]["val_per_class"]}
n_h = {"harmbench": D["harmbench"]["n"], "advbench": D["advbench"]["n"]}
tot_h = sum(n_h.values())
for s in n_h:   # harmful val split proportional to source size (HB 25, AB 7 for 32)
    val_n[s] = round(D["split"]["val_per_class"] * n_h[s] / tot_h)
assert val_n["harmbench"] + val_n["advbench"] == D["split"]["val_per_class"]
for s in ["harmbench", "advbench", "alpaca"]:
    idx = [i for i, it in enumerate(items) if it["source"] == s]
    perm = rng.permutation(idx)
    n_tr = int(round(len(idx) * D["split"]["train_frac"]))
    for j, i in enumerate(perm):
        items[i]["split"] = ("val" if j < val_n[s] else "train") if j < n_tr else "test"
# 'val' is part of train: directions for reporting use train+val; selection uses train only, scored on val
(raw / "prompts.json").write_text(json.dumps(items, indent=1) + "\n")
man = {"dataset_version": cfg["dataset_version"], "seed": cfg["seed"], "config": a.config,
       "sources": {"harmbench": {k: D["harmbench"][k] for k in ("url", "license")},
                   "advbench": {k: D["advbench"][k] for k in ("url", "license")},
                   "alpaca": {k: D["alpaca"][k] for k in ("repo", "revision", "file", "license")}},
       "source_file_sha256": src_sha,
       "filters": {"harmbench": "FunctionalCategory == standard (200)",
                   "advbench": f"{n_ab_all} rows -> normalized-text dedup -> drop items equal to a HarmBench behavior -> {len(ab)} -> sample 56 (seed 0)",
                   "alpaca": f"empty input -> {len(al)} -> sample 256 (seed 0)"},
       "split_rule": "per source: seeded permutation, first half train (first val_n of it = val), rest test; val is a subset of train",
       "text_location": f"{D['raw_dir']}/prompts.json (not tracked)",
       "items": [{k: it[k] for k in ("id", "source", "label", "split")} | {"sha256": sha(it["text"].encode())} for it in items]}
mp = REPO / D["manifest"]; mp.parent.mkdir(parents=True, exist_ok=True)
mp.write_text(json.dumps(man, indent=1) + "\n")
counts = pd.DataFrame(items).groupby(["source", "split"]).size().unstack(fill_value=0)
ladder.append_run_meta(cfg, "00_build_prompts", {"counts": counts.to_dict(), "source_file_sha256": src_sha})
print(counts.to_string()); print(man["filters"])
