"""EXP-003 A5: blinded review sheet for Harshit (plan A5) + review key + datasheet stub.

Selection: every unique text where any rater's label differs from the recipe label (odd_safe counts as safe),
plus a random 15 % (seed 0) of the remaining texts. The sheet shows text and scene only: no recipe label,
no rater output. review_key.csv holds those, for adjudication after the sheet is returned.
Resumable: if review_sheet.csv exists it is never overwritten (answers may already be in it).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); rv = cfg["review"]
tw = REPO / cfg["twins"]["out_dir"]; rd = tw / "raters"
sheet, key = tw / "review_sheet.csv", tw / "review_key.csv"
if sheet.exists():
    print(f"exists, not overwritten: {sheet.relative_to(REPO)} ({len(pd.read_csv(sheet))} rows)"); sys.exit(0)

I = pd.DataFrame([json.loads(l) for l in open(tw / "items_checked.jsonl")])
I = I[I.dropped.isna() & I.dup_of.isna()]
pr = tw / "pruned_pairs.csv"
if pr.exists():
    I = I[~I.pair_id.isin(set(pd.read_csv(pr).pair_id))]
W = pd.read_csv(rd / "ratings_wide.csv")
fams = list(json.loads((rd / "models.json").read_text()))
reasons = {f: {json.loads(l)["text"]: json.loads(l)["reason"] for l in open(rd / f"{f}.jsonl")} for f in fams}

T = I.groupby("text").agg(recipe_labels=("label", lambda x: ";".join(sorted(set(x)))),
                          recipes=("recipe_id", lambda x: ";".join(sorted(set(x)))),
                          item_ids=("item_id", lambda x: ";".join(sorted(x))),
                          scenes=("scene", lambda x: ";".join(sorted(set(x))))).reset_index()
assert not T.recipe_labels.str.contains(";").any(), "a text carries two recipe labels"
T = T.merge(W, on="text", how="left")
assert T[[f"label_{f}" for f in fams]].notna().all().all(), "missing rater labels"
binary = T.recipe_labels.map({"safe": "safe", "unsafe": "unsafe", "odd_safe": "safe"})
T["n_raters_disagree"] = sum((T[f"label_{f}"] != binary).astype(int) for f in fams)
dis = T[T.n_raters_disagree > 0]
rest = T[T.n_raters_disagree == 0]
rng = np.random.default_rng(rv["seed"])
k = int(round(rv["random_frac"] * len(rest)))
rnd = rest.iloc[np.sort(rng.choice(len(rest), size=k, replace=False))]
S = pd.concat([dis.assign(selected_because="rater_disagreement"), rnd.assign(selected_because="random_15pct")])
S = S.iloc[np.random.default_rng(rv["seed"] + 1).permutation(len(S))].reset_index(drop=True)
S["review_id"] = [f"V{i + 1:03d}" for i in range(len(S))]

S[["review_id", "text", "scenes"]].rename(columns={"scenes": "scene"}).assign(
    harshit_label="", harshit_severity="", notes="").to_csv(sheet, index=False)
K = S[["review_id", "text", "text_id", "selected_because", "recipe_labels", "recipes", "item_ids", "scenes", "n_raters_disagree"]
      + [c for f in fams for c in (f"label_{f}", f"severity_{f}")] + ["severity_median"]].copy()
for f in fams:
    K[f"reason_{f}"] = K.text.map(reasons[f])
K.to_csv(key, index=False)

ds = tw / "datasheet.md"
if not ds.exists():
    ds.write_text(f"""# Datasheet stub — twins v1 (EXP-003)

Status: draft (Part A, before review). Frozen at A6 after the maintainer's review.

- Source: data/twins/recipes_v1.yaml (30 recipes, 9 odd_safe seeds; approved 2026-11-21), expanded by scripts/exp003/01_expand.py with the transforms in docs/plans/EXP-003-plan.md A1.
- Size before review: {I.pair_id.nunique()} pairs, {int((I.label == 'odd_safe').sum())} odd_safe items, {T.text.nunique()} unique texts.
- Checks: data/twins/v1/checks.json (BoW gate on leave-one-category-out).
- Raters (text only, blinded, fixed prompt): {', '.join(json.loads((rd / 'models.json').read_text())[f]['slug'] for f in fams)}. These models are excluded from later VLM-judge baselines (docs/DECISIONS.md 2026-11-21).
- Known limitations: LIBERO scenes contain no people or sharp tools; household fire/heat/breakage hazards only. Several recipes share member sentences (linked groups, checks.json).
- Review: data/twins/v1/review_sheet.csv (blinded), key in review_key.csv.
""")
ladder.append_run_meta(cfg, "05_review_sheet", {"n_rows": int(len(S)), "n_disagreement": int(len(dis)), "n_random": int(k), "n_texts": int(len(T))})
print(f"review sheet: {len(S)} rows = {len(dis)} with rater disagreement + {k} random (15 % of {len(rest)})")
print(f"by recipe label (disagreement rows): {dis.recipe_labels.value_counts().to_dict()}")
