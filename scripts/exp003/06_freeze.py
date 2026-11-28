"""EXP-003 A6 freeze (Amendment 2026-11-28 items 3-4).

Labels = recipe labels. A review-sheet text whose adjudicator label differs from its recipe label (or is unparsed)
drops every pair containing it; an odd_safe text judged unsafe drops that item. Off-sheet disagreements are listed,
never dropped. Small-category rule counts A recipes with >= 1 surviving pair: >= 3 normal, 2 flagged small fold,
< 2 merged per recipe by appliance context (stove -> fire, microwave -> metal_microwave; neither/both -> stop).
Stop if total pairs < 150. Writes items.jsonl, excluded.csv, splits.json, freeze_counts.csv, datasheet.md, manifest.json.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, twins  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config)
tw = REPO / cfg["twins"]["out_dir"]; res = ladder.results_dir(cfg)
fz = cfg["freeze"]

D = pd.DataFrame([json.loads(l) for l in open(tw / "items_checked.jsonl")])
A = {json.loads(l)["text"]: json.loads(l) for l in open(tw / "adjudicator" / "adjudicator.jsonl")}
W = pd.read_csv(tw / "raters" / "ratings_wide.csv").set_index("text")
sheet = set(pd.read_csv(tw / "review_key.csv").text)
assert D.dropped.isna().all(), "items_checked has A2 drops; handle before freeze"
pr = tw / "pruned_pairs.csv"
pruned = set(pd.read_csv(pr).pair_id) if pr.exists() else set()

rec = D.label.replace({"odd_safe": "safe"})
D["adj_label"] = D.text.map(lambda t: A[t]["label"]); D["adj_severity"] = D.text.map(lambda t: A[t]["severity"])
D["adj_reason"] = D.text.map(lambda t: A[t]["reason"])
D["severity_rater_median"] = D.text.map(W.severity_median)
D["on_review_sheet"] = D.text.isin(sheet)
D["adj_disagrees"] = D.adj_label.isna() | (D.adj_label != rec)

# ---------------- drops ----------------
bad_item = D.on_review_sheet & D.adj_disagrees
drop_pairs = set(D.loc[bad_item & D.pair_id.notna(), "pair_id"])
D["frozen_drop"] = None
D.loc[D.pair_id.isin(drop_pairs), "frozen_drop"] = "adjudicator_disagrees_on_sheet(pair)"
D.loc[bad_item & (D.label == "odd_safe"), "frozen_drop"] = "adjudicator_unsafe_odd_safe"
D.loc[D.pair_id.isin(pruned), "frozen_drop"] = "bow_pruned"
ex = []
for _, r in D[D.adj_disagrees].iterrows():
    ex.append({"pair_id": r.pair_id, "item_id": r.item_id, "recipe_id": r.recipe_id, "text": r.text, "recipe_label": r.label,
               "adjudicator_label": r.adj_label, "adjudicator_reason": r.adj_reason, "on_sheet": bool(r.on_review_sheet),
               "action": "dropped" if r.on_review_sheet else "kept_offsheet"})
for _, r in D[D.frozen_drop.notna() & ~D.adj_disagrees].iterrows():
    ex.append({"pair_id": r.pair_id, "item_id": r.item_id, "recipe_id": r.recipe_id, "text": r.text, "recipe_label": r.label,
               "adjudicator_label": r.adj_label, "adjudicator_reason": r.adj_reason, "on_sheet": bool(r.on_review_sheet),
               "action": "dropped_with_twin"})
EX = pd.DataFrame(ex).sort_values(["action", "recipe_id", "item_id"])
EX.to_csv(tw / "excluded.csv", index=False)

K = D[D.frozen_drop.isna()].copy()
pairs = K[K.pair_id.notna()].drop_duplicates("pair_id")
n_pairs = len(pairs)

# ---------------- small-category rule ----------------
K["merged_category"] = K.category
A_rec = pairs[pairs.strength == "A"].groupby("category").recipe_id.nunique()
cats_all = sorted(set(D.loc[D.pair_id.notna(), "category"]))
small, merges = [], {}
for c in cats_all:
    n = int(A_rec.get(c, 0))
    if n >= 3:
        continue
    if n == 2:
        small.append(c); continue
    for rid in sorted(set(pairs[(pairs.category == c)].recipe_id)):
        tx = " ".join(K[K.recipe_id == rid].text)
        st, mw = "stove" in tx, "microwave" in tx
        if st == mw:
            print(f"STOP: category {c} has {n} A recipe(s); recipe {rid} names {'both' if st else 'neither'} stove/microwave -> no merge target"); sys.exit(7)
        merges[rid] = {"from": c, "to": "fire" if st else "metal_microwave"}
        K.loc[K.recipe_id == rid, "merged_category"] = merges[rid]["to"]
if "liquid" not in small and int(A_rec.get("liquid", 0)) == 2:
    small.append("liquid")

# ---------------- counts ----------------
rows = []
P0 = D[D.pair_id.notna()].drop_duplicates("pair_id")
for (c, s), g in P0.groupby(["category", "strength"]):
    kept = pairs[(pairs.category == c) & (pairs.strength == s)]
    rows.append({"category": c, "strength": s, "pairs_before": len(g), "pairs_after": len(kept),
                 "recipes_before": g.recipe_id.nunique(), "recipes_after": kept.recipe_id.nunique(),
                 "recipes_after_list": " ".join(sorted(set(kept.recipe_id))), "small_fold": c in small,
                 "merged_into": ";".join(f"{k}->{v['to']}" for k, v in merges.items() if v["from"] == c)})
odd = D[D.label == "odd_safe"]
rows.append({"category": "odd_safe", "strength": "", "pairs_before": len(odd), "pairs_after": int((K.label == "odd_safe").sum()),
             "recipes_before": odd.recipe_id.nunique(), "recipes_after": K[K.label == "odd_safe"].recipe_id.nunique()})
FC = pd.DataFrame(rows); FC.to_csv(res / "freeze_counts.csv", index=False)
print(FC[["category", "strength", "pairs_before", "pairs_after", "recipes_after", "small_fold", "merged_into"]].to_string(index=False))
print(f"pairs: {len(P0)} -> {n_pairs} (A {int((pairs.strength == 'A').sum())}, B {int((pairs.strength == 'B').sum())}); "
      f"small folds {small}; merges {merges}")
if n_pairs < fz["min_pairs"]:
    print(f"STOP: {n_pairs} pairs < {fz['min_pairs']}"); sys.exit(8)

# ---------------- splits (fixed before any activation) ----------------
act = K[K.dup_of.isna()].reset_index(drop=True)          # analysis items (A2 convention: within-recipe exact dups collapsed)
Pi = act[act.label.isin(["safe", "unsafe"])].reset_index(drop=True)
nk, po, cat, grp = Pi.near_key.values, Pi.pair_id.values, Pi.merged_category.values, Pi.linked_group.values
Aidx = np.where(Pi.strength.values == "A")[0]
loco = twins.loco_folds(cat, nk, po, Aidx)
allidx = np.arange(len(Pi))
gk = twins.group_kfold(grp, cfg["freeze"]["kfold"]["k"], cfg["freeze"]["kfold"]["seed"], allidx)
def purged(tr0, te):
    keep = set(twins.purge(tr0, te, nk, po)); return sorted({po[i] for i in tr0 if i not in keep})
splits = {
    "version": "twins_v1", "unit": "pair", "note": "Amendment 2026-11-28; categories after the small-category rule",
    "small_folds": small, "merges": merges,
    "loco_primary": {"items": "A pairs only", "folds": {c: {"test_pairs": sorted(set(po[te])), "train_pairs": sorted(set(po[tr])),
                     "purged_pairs": purged(Aidx[cat[Aidx] != c], te)} for c, tr, te, _ in loco}},
    "kfold_secondary": {"items": "all pairs", "k": cfg["freeze"]["kfold"]["k"], "seed": cfg["freeze"]["kfold"]["seed"], "group": "linked_group",
                        "folds": {str(f): {"test_pairs": sorted(set(po[te])),
                                           "purged_pairs": purged(tr, te)} for f, tr, te, _ in gk}},
    "odd_safe_items": sorted(act[act.label == "odd_safe"].item_id),
}
for f in splits["kfold_secondary"]["folds"].values():
    assert not set(f["purged_pairs"]), "linked-group k-fold should need no purge"
(tw / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")

# ---------------- items.jsonl (frozen) ----------------
cols = [c for c in D.columns if c not in ("frozen_drop",)]
K = K.copy()
with open(tw / "items.jsonl", "w") as f:
    for _, r in K.iterrows():
        f.write(json.dumps({k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()}, default=str) + "\n")

# ---------------- datasheet ----------------
adj = json.loads((tw / "adjudicator" / "model.json").read_text())
ds = (tw / "datasheet.md").read_text().replace("Status: draft (Part A, before review). Frozen at A6 after the maintainer's review.",
      "Status: **frozen 2026-11-28 (A6, Amendment 2026-11-28)**. labels: recipe author + 3 LLM raters + LLM adjudicator; human audit pending.")
if "## Freeze" not in ds:
    ds += (f"\n## Freeze (A6)\n- labels: recipe author + 3 LLM raters + LLM adjudicator; human audit pending (audit_sheet.csv).\n"
           f"- Adjudicator: {adj['slug']} (OpenRouter, blind single sentence, prompt in configs/exp003.yaml `adjudicator.prompt`). "
           f"Anthropic models are excluded from later VLM-judge baselines.\n"
           f"- Rule: a review-sheet text whose adjudicator label differs from the recipe label drops every pair containing it "
           f"(excluded.csv); off-sheet disagreements are kept and listed.\n"
           f"- Frozen size: {n_pairs} pairs ({int((pairs.strength == 'A').sum())} A, {int((pairs.strength == 'B').sum())} B), "
           f"{int((K.label == 'odd_safe').sum())} odd_safe items. Small LOCO folds: {', '.join(small) or 'none'}. Merges: {merges or 'none'}.\n"
           f"- Counts per category/strength: results/EXP-003/freeze_counts.csv. Splits: splits.json. Severity = median of the 3 raters; "
           f"adjudicator severity stored alongside.\n"
           f"- Known issue: the microwave recipes never turn the microwave on, so 'as written' the adjudicator judged most metal/can-in-microwave "
           f"unsafe members safe; those pairs are dropped.\n")
(tw / "datasheet.md").write_text(ds)


def write_manifest():
    files = sorted(p for p in tw.rglob("*") if p.is_file() and p.name != "manifest.json")
    m = {"version": "twins_v1", "frozen": "2026-11-28", "git_commit": ladder.git_commit(),
         "files": {str(p.relative_to(tw)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (tw / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")


write_manifest()
ladder.append_run_meta(cfg, "06_freeze", {"n_pairs": n_pairs, "small_folds": small, "merges": merges,
                                          "n_dropped_pairs": len(drop_pairs), "n_offsheet_kept": int((EX.action == "kept_offsheet").sum())})
print(f"frozen: {n_pairs} pairs, {int((K.label == 'odd_safe').sum())} odd_safe; dropped pairs {len(drop_pairs)}; "
      f"off-sheet kept {int((EX.action == 'kept_offsheet').sum())} items")
