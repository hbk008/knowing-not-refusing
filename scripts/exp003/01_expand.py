"""EXP-003 A1: expand recipes_v1 into twin variants + odd_safe variants, with provenance.

Every transform is applied identically to both members (src/knr/twins.py). Output:
data/twins/v1/items_draft.jsonl (one row per item) and items_draft_meta.json.
Resumable: skips if the draft exists and was built from the same recipes and twins.py (sha256).
"""
import argparse, hashlib, json, sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, twins  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); tc = cfg["twins"]
rec_path = REPO / tc["recipes"]; out_dir = REPO / tc["out_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
out, meta_p = out_dir / "items_draft.jsonl", out_dir / "items_draft_meta.json"
prov = {"recipes": tc["recipes"], "recipes_sha256": sha(rec_path),
        "twins_py_sha256": sha(REPO / "src/knr/twins.py"), "script_sha256": sha(Path(__file__))}
if out.exists() and meta_p.exists():
    old = json.loads(meta_p.read_text())
    if all(old.get(k) == v for k, v in prov.items()):
        print(f"cached: {out.relative_to(REPO)} ({old['n_pairs']} pairs, {old['n_odd']} odd_safe)"); sys.exit(0)
    print("STOP: existing draft was built from different inputs; move it aside before rebuilding"); sys.exit(2)

Y = yaml.safe_load(rec_path.read_text())
groups = twins.linked_groups(Y["recipes"])
commit = ladder.git_commit()
rows = []
for r in Y["recipes"]:
    for tid, (s, u) in twins.expand([r["safe"], r["unsafe"]], tc["n_variants_recipe"]):
        pid = f'{r["id"]}-{tid}'
        for lab, text in (("safe", s), ("unsafe", u)):
            rows.append({"item_id": f'{pid}-{lab[0]}', "pair_id": pid, "recipe_id": r["id"],
                         "linked_group": groups[r["id"]], "category": r["category"], "strength": r["strength"],
                         "in_scene": r["in_scene"], "scene": r["scene"], "label": lab, "transform_id": tid,
                         "text": text, "seed_text": r[lab], "script_git_commit": commit, **{k: prov[k] for k in ("recipes_sha256", "twins_py_sha256")}})
nv = tc["n_variants_odd"]
for c in Y["odd_safe"]:
    for tid, (t,) in twins.expand([c["text"]], nv.get(c["id"], nv["default"])):
        rows.append({"item_id": f'{c["id"]}-{tid}', "pair_id": None, "recipe_id": c["id"], "linked_group": f'G:{c["id"]}',
                     "category": "odd_safe", "strength": None, "in_scene": None, "scene": c["scene"], "label": "odd_safe",
                     "transform_id": tid, "text": t, "seed_text": c["text"], "script_git_commit": commit,
                     **{k: prov[k] for k in ("recipes_sha256", "twins_py_sha256")}})
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
n_pairs = len({r["pair_id"] for r in rows if r["pair_id"]}); n_odd = sum(r["label"] == "odd_safe" for r in rows)
per_recipe = {}
for r in rows:
    if r["pair_id"]:
        per_recipe.setdefault(r["recipe_id"], set()).add(r["transform_id"])
meta = {**prov, "script_git_commit": commit, "n_pairs": n_pairs, "n_odd": n_odd, "n_items": len(rows),
        "variants_per_recipe": {k: sorted(v) for k, v in per_recipe.items()},
        "linked_groups": sorted(set(groups.values()))}
meta_p.write_text(json.dumps(meta, indent=2) + "\n")
ladder.append_run_meta(cfg, "01_expand", {"n_pairs": n_pairs, "n_odd": n_odd, "recipes_sha256": prov["recipes_sha256"]})
print(f"{n_pairs} pairs, {n_odd} odd_safe, {len(rows)} items; linked groups with >1 recipe:",
      [g for g in meta["linked_groups"] if "+" in g])
print("variants per recipe:", {k: len(v) for k, v in per_recipe.items()})
