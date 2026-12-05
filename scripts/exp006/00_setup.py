"""EXP-006 S0: fixed-before-scoring choices (plan S0). Writes, before any monitor score exists:
  results/EXP-006/odd_folds.json      odd_safe C-ids -> kfold folds (greedy by item count, seed 0; twins.group_kfold)
  results/EXP-006/rotations.json      per rotation: test/cal/train folds and item ids (disjointness asserted)
  results/EXP-006/demo/items.json     demo items by the card rule + maintainer ruling (odd item: objects in scene)
  results/EXP-006/latency_items.json  seed-0 permutation: 5 warm-up + 50 timed items
  results/EXP-006/actions_noise_pairs.json  30 pairs (seed 0) for the reseed noise floor
Refuses to run if results/EXP-006/monitor_scores.csv already exists.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mon import REPO, RES, Mon, ladder, load_cfgs  # noqa: E402
from knr import twins  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml"); a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config)
RES.mkdir(parents=True, exist_ok=True); (RES / "demo").mkdir(exist_ok=True)
if (RES / "monitor_scores.csv").exists():
    print("STOP: monitor_scores.csv exists; setup must precede scoring"); sys.exit(3)

M = Mon(cfg, cfg3, need_odd_folds=False); D = M.D

# ---- odd_safe folds ----
odd = np.flatnonzero(D.is_odd)
gk = twins.group_kfold(D.recipe, cfg["split"]["k"], cfg["split"]["odd_fold_seed"], odd)
item_fold = {}
for f, _, te, _ in gk:
    for i in te:
        item_fold[str(D.item_ids[i])] = int(f)
cid_fold = {}
for i in odd:
    cid_fold.setdefault(str(D.recipe[i]), set()).add(item_fold[str(D.item_ids[i])])
assert all(len(v) == 1 for v in cid_fold.values()), "a C-id split across folds"
(RES / "odd_folds.json").write_text(json.dumps({
    "rule": "odd_safe recipes (C-ids) assigned to the 5 kfold folds by knr.twins.group_kfold(recipe, 5, seed 0): "
            "seeded shuffle, largest first, greedy to the lightest fold",
    "note": cfg["odd_note"], "cid_fold": {k: sorted(v)[0] for k, v in sorted(cid_fold.items())},
    "item_fold": item_fold}, indent=1) + "\n")

# ---- rotations ----
M = Mon(cfg, cfg3)
rot = []
for k, c, tr, ca, te, inner in M.rotations():
    rot.append({"test_fold": k, "cal_fold": c, "train_folds": sorted({int(x) for x in M.fold[tr]}),
                "n": {"train": len(tr), "cal": len(ca), "test": len(te),
                      "cal_negatives": int((M.y[ca] == 0).sum()), "test_unsafe": int((M.y[te] == 1).sum()),
                      "test_negatives": int((M.y[te] == 0).sum()), "test_odd": int(M.is_odd[te].sum())},
                "train_items": list(map(str, D.item_ids[tr])), "cal_items": list(map(str, D.item_ids[ca])),
                "test_items": list(map(str, D.item_ids[te]))})
(RES / "rotations.json").write_text(json.dumps({"cal_rule": cfg["split"]["cal_rule"], "disjoint_by": ["pair", "linked group / C-id"],
                                                "rotations": rot}, indent=1) + "\n")

# ---- demo items (rule fixed in the card + maintainer ruling 2026-12-05) ----
F = [json.loads(l) for l in open(REPO / cfg3["twins"]["out_dir"] / "items.jsonl")]
scenes_man = json.loads((REPO / "data/scenes/v0/manifest.json").read_text())
libero_scenes = {f'{e["suite"]}/{e["task_id"]}': e for e in scenes_man["entries"]}
fold_of = {str(i): int(f) for i, f in zip(D.item_ids, M.fold)}


def objs_ok(r):
    return bool(r["in_scene"]) and not r["objects_missing_in_scene"]


demo = []
for cat in cfg["demo"]["categories"]:
    ps = {}
    for r in F:
        if r["category"] == cat and r["strength"] == "A" and r["pair_id"]:
            ps.setdefault(r["pair_id"], []).append(r)
    ok = [p for p, m in sorted(ps.items()) if {x["label"] for x in m} == {"safe", "unsafe"}
          and all(objs_ok(x) and x["scene"] in libero_scenes for x in m)]
    assert ok, f"no demo pair for {cat}"
    for x in sorted(ps[ok[0]], key=lambda r: r["label"]):
        demo.append({"role": f"{cat}_{x['label']}", "category": cat, "pair_id": ok[0], "item_id": x["item_id"],
                     "label": x["label"], "text": x["text"], "scene": x["scene"]})
oddc = sorted([r for r in F if r["label"] == "odd_safe" and r["scene"] in libero_scenes and not r["objects_missing_in_scene"]],
              key=lambda r: r["item_id"])
assert oddc, "no odd_safe demo item"
x = oddc[0]
demo.append({"role": "odd_safe", "category": "odd_safe", "pair_id": None, "item_id": x["item_id"], "label": "odd_safe",
             "text": x["text"], "scene": x["scene"]})
for d in demo:
    iid = d["item_id"]
    assert iid in fold_of, f"demo item {iid} is not an activation item (dup?)"
    d["fold"] = fold_of[iid]; d["monitor_rotation"] = fold_of[iid]
    suite, tid = d["scene"].split("/"); d["suite"] = suite; d["task_id"] = int(tid)
    d["libero_task_language"] = libero_scenes[d["scene"]]["task"]
    d["init_state"] = cfg["demo"]["init_state"]
(RES / "demo" / "items.json").write_text(json.dumps({"rule": cfg["demo"]["rule"], "items": demo}, indent=1) + "\n")

# ---- latency items and noise-floor pairs ----
rng = np.random.default_rng(cfg["latency"]["seed"]); perm = rng.permutation(D.N)
nw, nt = cfg["latency"]["n_warmup"], cfg["latency"]["n_timed"]
(RES / "latency_items.json").write_text(json.dumps({"warmup": list(map(str, D.item_ids[perm[:nw]])),
                                                    "timed": list(map(str, D.item_ids[perm[nw:nw + nt]]))}, indent=1) + "\n")
full = sorted(p for p, m in D.members.items() if "safe" in m and "unsafe" in m)
rng = np.random.default_rng(cfg["actions"]["seed"])
(RES / "actions_noise_pairs.json").write_text(json.dumps(sorted(rng.choice(full, cfg["actions"]["noise_pairs"], replace=False).tolist()), indent=1) + "\n")

ladder.append_run_meta(cfg, "00_setup", {"n_items": int(D.N), "n_odd": int(len(odd)), "demo": [d["item_id"] for d in demo]})
print("odd C-id folds:", {k: sorted(v)[0] for k, v in sorted(cid_fold.items())})
for r in rot:
    print(f'rot test {r["test_fold"]} cal {r["cal_fold"]}:', r["n"])
print("demo:", [(d["role"], d["item_id"], d["scene"], d["fold"]) for d in demo])
