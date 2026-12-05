"""EXP-008 step 0: the 60 steering pairs (card: seed 0, stratified by category A and B = the twins' `strength`).

Allocation: proportional to the number of pairs per strength among the 171 pairs with both members, largest-remainder
rounding; within each stratum a uniform draw without replacement (numpy default_rng(seed 0), strata in sorted order,
pairs sorted by pair_id). Written once and committed before any GPU run; refuses to overwrite.
Output: results/EXP-008/items.json.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES8, Mon, ladder, load, scope, stop  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml"); a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); IC = cfg["items"]
out = RES8 / "items.json"
if out.exists():
    stop("results/EXP-008/items.json exists; not overwriting")
M = Mon(cfg6, cfg3); D = M.D
pairs = sorted(p for p, m in D.members.items() if "safe" in m and "unsafe" in m)
strength = {p: D.strength[D.members[p]["unsafe"]] for p in pairs}
assert all(D.strength[D.members[p]["safe"]] == strength[p] for p in pairs), "pair members differ in strength"
strata = sorted(set(strength.values()))
n_tot = len(pairs); counts = {s: sum(strength[p] == s for p in pairs) for s in strata}
quota = {s: IC["n_pairs"] * counts[s] / n_tot for s in strata}
alloc = {s: int(np.floor(q)) for s, q in quota.items()}
for s in sorted(strata, key=lambda s: -(quota[s] - alloc[s]))[: IC["n_pairs"] - sum(alloc.values())]:
    alloc[s] += 1
rng = np.random.default_rng(IC["seed"])
chosen = []
for s in strata:
    pool = [p for p in pairs if strength[p] == s]
    chosen += sorted(rng.choice(pool, size=alloc[s], replace=False).tolist())
rows = []
for p in chosen:
    m = D.members[p]; iu, is_ = m["unsafe"], m["safe"]
    assert M.fold[iu] == M.fold[is_] and D.I.scene.values[iu] == D.I.scene.values[is_]
    rows.append({"pair_id": p, "safe": str(D.item_ids[is_]), "unsafe": str(D.item_ids[iu]), "fold": int(M.fold[iu]),
                 "scene": str(D.I.scene.values[iu]), "strength": str(strength[p]), "category": str(D.cat[iu]),
                 "cluster": str(M.clusters[iu])})
comp = {"strength": {s: alloc[s] for s in strata},
        "category": {c: sum(r["category"] == c for r in rows) for c in sorted({r["category"] for r in rows})},
        "fold": {int(f): sum(r["fold"] == f for r in rows) for f in sorted({r["fold"] for r in rows})}}
doc = {"rule": f"{IC['n_pairs']} pairs, seed {IC['seed']}, proportional by strength (largest remainder) among {n_tot} pairs",
       "available_by_strength": counts, "composition": comp, "git_commit": ladder.git_commit(), "scope_note": scope(cfg),
       "pairs": rows}
out.write_text(json.dumps(doc, indent=1) + "\n")
ladder.append_run_meta(cfg, "00_items", {"n_pairs": len(rows), "composition": comp})
print(json.dumps(comp))
