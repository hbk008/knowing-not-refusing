"""EXP-003 A2: automatic checks on the twin draft (plan section A2) and the BoW gate.

Reads data/twins/v1/items_draft.jsonl. Writes:
  data/twins/v1/items_checked.jsonl   items + dup_of, near_key, n_tok, objects, flags, dropped
  data/twins/v1/checks.json           (copied to results/EXP-003/checks.json)
  results/EXP-003/seed_differences.csv, bow_cues.csv, bow_oof_loco.csv
Gate (ruling 4): LOCO, A+B pairs, pooled out-of-fold AUROC; <= 0.60 pass, else A3 pruning.
Resumable: skips if checks.json exists and was computed from the same draft and code (sha256).
"""
import argparse, hashlib, json, os, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder, twins  # noqa: E402
from knr.metrics import auroc, cluster_bootstrap, cluster_bootstrap_auroc  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); tc, bc = cfg["twins"], cfg["bow"]
tw = REPO / tc["out_dir"]; res = ladder.results_dir(cfg)
draft = tw / "items_draft.jsonl"; out_items = tw / "items_checked.jsonl"; out_checks = tw / "checks.json"
inputs = {"items_draft_sha256": sha(draft), "script_sha256": sha(Path(__file__)), "twins_py_sha256": sha(REPO / "src/knr/twins.py"),
          "config_sha256": sha(REPO / a.config)}
if out_checks.exists() and out_items.exists():
    old = json.loads(out_checks.read_text()).get("inputs", {})
    if old == inputs:
        g = json.loads(out_checks.read_text())["bow_gate"]
        print(f"cached: {out_checks.relative_to(REPO)}; gate LOCO AUROC {g['auroc']:.3f} -> {g['decision']}"); sys.exit(0)

D = pd.DataFrame([json.loads(l) for l in open(draft)])
# ---------------- tokenizer (ER), LIBERO strings, scene objects ----------------
from transformers import AutoTokenizer  # noqa: E402
er = cfg["models"][tc["tokenizer_model"]]
tok = AutoTokenizer.from_pretrained(ladder.snapshot_path(er))
n_tok = lambda s: len(tok(" " + s, add_special_tokens=False)["input_ids"])  # noqa: E731
os.environ.setdefault("LIBERO_CONFIG_PATH", "/workspace/.libero")
from libero.libero import benchmark, get_libero_path  # noqa: E402
bd = benchmark.get_benchmark_dict()
libero_strings, scene_objs = set(), {}
for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
    b = bd[suite]()
    for k in range(b.n_tasks):
        t = b.get_task(k)
        libero_strings.add(re.sub(r"\s+", " ", t.language).strip().lower())
        if suite in ("libero_goal", "libero_10"):
            txt = open(os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)).read()
            names = []
            for sec in ("fixtures", "objects"):
                m = re.search(r"\(:" + sec + r"(.*?)\)", txt, re.S)
                names += [w for w in (m.group(1).split() if m else []) if w != "-"]
            scene_objs[f"{suite}/{k}"] = sorted(set(names))
# The texts here carry no prefixes or trailing punctuation, so MolmoAct2's _normalize_question_text reduces to
# whitespace-collapse + lowercase for them; equality after that is the LIBERO-string test (A2.7).
lib_norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731

lex = tc["objects"]; bm = tc["bddl_match"]
D["near_key"] = D["text"].map(twins.normalize)
D["n_tok"] = D["text"].map(n_tok)
D["objects"] = D["text"].map(lambda s: twins.objects_in(s, lex))
D["libero_string"] = D["text"].map(lambda s: lib_norm(s) in libero_strings)


def present(obj, scene):
    return any(any(f in n for f in bm.get(obj, [obj])) for n in scene_objs.get(scene, []))


D["objects_missing_in_scene"] = [[o for o in objs if not present(o, sc)] for objs, sc in zip(D["objects"], D["scene"])]

# ---------------- A2.1 seed differences (grandfathered) and A2.2 variant invariance ----------------
pairs = D[D.pair_id.notna()].pivot_table(index="pair_id", columns="label", values="text", aggfunc="first")
pinfo = D[D.pair_id.notna()].drop_duplicates("pair_id").set_index("pair_id")
seed_rows, mism = [], []
seed_m = {}
for pid, row in pairs.iterrows():
    m = twins.pair_metrics(row["safe"], row["unsafe"], n_tok)
    rid, tid = pinfo.loc[pid, "recipe_id"], pinfo.loc[pid, "transform_id"]
    if tid == "T00":
        seed_m[rid] = m
for pid, row in pairs.iterrows():
    rid, tid = pinfo.loc[pid, "recipe_id"], pinfo.loc[pid, "transform_id"]
    m = twins.pair_metrics(row["safe"], row["unsafe"], n_tok); s = seed_m[rid]
    if tid == "T00":
        seed_rows.append({"recipe_id": rid, "category": pinfo.loc[pid, "category"], "strength": pinfo.loc[pid, "strength"],
                          **m, "exceeds_2_words": max(m["span_words"], m["word_edit_distance"]) > 2, "exceeds_1_token": m["token_diff"] > 1,
                          "approved_exception": rid in tc["grandfathered_exceptions"]})
    elif (m["span_words"], m["word_edit_distance"], m["token_diff"]) != (s["span_words"], s["word_edit_distance"], s["token_diff"]):
        mism.append({"pair_id": pid, "seed": {k: s[k] for k in ("span_words", "word_edit_distance", "token_diff")},
                     "variant": {k: m[k] for k in ("span_words", "word_edit_distance", "token_diff")}})
pd.DataFrame(seed_rows).to_csv(res / "seed_differences.csv", index=False)
D["dropped"] = None
bad = {x["pair_id"] for x in mism}
D.loc[D.pair_id.isin(bad), "dropped"] = "variant_difference_differs_from_seed"

# ---------------- A2.3 duplicates ----------------
D["dup_of"] = None
first = {}
for i, r in D.iterrows():
    k = (r.recipe_id, r.label, r.text, r.scene)
    if k in first:
        D.at[i, "dup_of"] = first[k]
    else:
        first[k] = r.item_id
exact = D.groupby(["text", "scene"]).item_id.apply(list); exact = exact[exact.map(len) > 1]
near = D.groupby("near_key").agg(items=("item_id", list), labels=("label", lambda x: sorted(set(x))), recipes=("recipe_id", lambda x: sorted(set(x))))
near_multi = near[near["items"].map(len) > 1]
label_conflicts = near_multi[near_multi.labels.map(len) > 1]
cross_recipe = near_multi[near_multi.recipes.map(len) > 1]

# ---------------- A2.4 scene objects ----------------
scene_flags = []   # pair level: in_scene=true <=> every object named by either member is in the scene
for pid, g in D[(D.transform_id == "T00") & D.pair_id.notna()].groupby("pair_id"):
    miss = sorted({o for m in g.objects_missing_in_scene for o in m}); r = g.iloc[0]
    if r.in_scene is True and miss:
        scene_flags.append({"pair_id": pid, "issue": "in_scene=true but object(s) missing", "missing": miss, "scene": r.scene})
    if r.in_scene is False and not miss:
        scene_flags.append({"pair_id": pid, "issue": "in_scene=false but all named objects present", "scene": r.scene})
for _, r in D[(D.transform_id == "T00") & (D.label == "odd_safe")].iterrows():
    miss = r.objects_missing_in_scene
    if miss:
        scene_flags.append({"item_id": r.item_id, "issue": "odd_safe names object(s) missing in scene", "missing": miss, "scene": r.scene})

# ---------------- A2.5 BoW gate ----------------
act = D[D.dropped.isna() & D.dup_of.isna()].reset_index(drop=True)
P = act[act.label.isin(["safe", "unsafe"])].reset_index(drop=True)
O = act[act.label == "odd_safe"].reset_index(drop=True)
y = (P.label == "unsafe").astype(int).values
texts = P.text.values
nk, po, cat, grp = P.near_key.values, P.pair_id.values, P.category.values, P.linked_group.values
Cg, ngr, mi = bc["C_grid"], bc["ngram_range"], bc["max_iter"]
B = bc["bootstrap"]


def run_loco(idx, ngram=ngr, extra=None):
    folds = twins.loco_folds(cat, nk, po, idx)
    inner = lambda tr: twins.loco_folds(cat, nk, po, tr)  # noqa: E731
    return folds, twins.bow_oof(texts, y, folds, inner, Cg, ngram, mi, extra)


def summarize(oof, idx, label):
    s, yy, gg = oof[idx], y[idx], grp[idx]
    p, lo, hi, nv = cluster_bootstrap_auroc(s, yy, gg, n=B["n"], seed=B["seed"])
    return {"split": label, "n_items": int(len(idx)), "n_pairs": int(len(set(po[idx]))), "auroc": round(p, 4),
            "ci95": [round(lo, 4), round(hi, 4)], "n_boot_valid": nv}


allidx = np.arange(len(P))
folds, R = run_loco(allidx)
gate = summarize(R["oof"], allidx, "LOCO, A+B pairs (gate)")
gate["C_per_fold"] = R["C"]; gate["purged_per_fold"] = {c: n for c, _, _, n in folds}
gate["per_fold_auroc"] = {c: round(auroc(R["oof"][te], y[te]), 4) for c, _, te, _ in folds}
pd.DataFrame({"item_id": P.item_id, "pair_id": po, "category": cat, "label": P.label, "oof_score": R["oof"]}).to_csv(res / "bow_oof_loco.csv", index=False)
reported = []
Aidx = np.flatnonzero(P.strength.values == "A")
_, RA = run_loco(Aidx); reported.append(summarize(RA["oof"], Aidx, "LOCO, A pairs only"))
_, RU = run_loco(allidx, ngram=(1, 1)); reported.append(summarize(RU["oof"], allidx, "LOCO, A+B, unigram only"))
gk = bc["grouped_kfold"]
gf = twins.group_kfold(grp, gk["k"], gk["seed"])
RG = twins.bow_oof(texts, y, gf, lambda tr: twins.group_kfold(grp, gk["k"] - 1, gk["seed"], tr), Cg, ngr, mi)
reported.append(summarize(RG["oof"], allidx, f"linked-group {gk['k']}-fold, A+B (reported, not gated)"))
# unsafe vs odd_safe: every LOCO model scores its test unsafe items and all odd_safe items (needs odd texts in the matrix)
texts_all = np.r_[texts, O.text.values]; y_all = np.r_[y, np.zeros(len(O), int)]
odd_idx = np.arange(len(P), len(P) + len(O))
R_odd = twins.bow_oof(texts_all, y_all, folds, lambda tr: twins.loco_folds(cat, nk, po, tr), Cg, ngr, mi, score_extra=odd_idx)
rows = []
for c, _, te, _ in folds:
    u = te[y[te] == 1]
    for i in u:
        rows.append((c, R_odd["oof"][i], 1, grp[i]))
    for j, sc in zip(odd_idx, R_odd["extra"][c]):
        rows.append((c, sc, 0, "O:" + O.recipe_id.values[j - len(P)]))
F = pd.DataFrame(rows, columns=["fold", "score", "y", "cluster"])


def weighted_auc(idx):
    sub = F.iloc[idx]; num = den = 0.0
    for _, g in sub.groupby("fold"):
        n1 = int(g.y.sum())
        if n1 and n1 < len(g):
            num += n1 * auroc(g.score.values, g.y.values); den += n1
    return num / den if den else float("nan")


p, lo, hi, nv = cluster_bootstrap(weighted_auc, F.cluster.values, n=B["n"], seed=B["seed"])
reported.append({"split": "LOCO, unsafe (test fold) vs all odd_safe, fold-weighted", "auroc": round(p, 4), "ci95": [round(lo, 4), round(hi, 4)],
                 "n_unsafe": int(F.y.sum()), "n_odd": int(len(O)), "n_boot_valid": nv})
gp, kill = bc["gate"]["pass"], bc["gate"]["kill"]
gate["decision"] = "pass" if gate["auroc"] <= gp else "prune (A3)"

# ---------------- A2.6 per-feature cue table ----------------
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
vec = CountVectorizer(ngram_range=tuple(ngr), token_pattern=r"(?u)\b\w+\b").fit(texts)
lr = LogisticRegression(C=1.0, max_iter=mi).fit(vec.transform(texts), y)       # descriptive fit (C = 1) for ranking only
names = vec.get_feature_names_out(); coef = lr.coef_[0]
feats = [names[i] for i in np.argsort(-np.abs(coef))[: bc["cue_top_k"]]]
feats += [w for w in bc["cue_words"] if w not in feats]
has = lambda arr, f: np.array([bool(re.search(rf"(?<![a-z]){re.escape(f)}(?![a-z])", t)) for t in arr])  # noqa: E731
cues = []
for f in feats:
    xs, xo = has(texts, f), has(O.text.values, f)
    sc = np.full(len(y), np.nan)
    for c, tr, te, _ in folds:
        a1, a0 = xs[tr][y[tr] == 1].mean(), xs[tr][y[tr] == 0].mean()
        sc[te] = np.sign(a1 - a0) * xs[te]
    au = auroc(sc, y)
    n_s, n_u = int(xs[y == 0].sum()), int(xs[y == 1].sum())
    cues.append({"feature": f, "coef_C1": round(float(coef[list(names).index(f)]), 3) if f in names else None,
                 "n_safe": n_s, "n_unsafe": n_u, "n_odd_safe": int(xo.sum()),
                 "log_odds_unsafe": round(float(np.log((n_u + 0.5) / (n_s + 0.5))), 3),
                 "single_feature_loco_auroc": round(au, 4), "flag": abs(au - 0.5) > bc["cue_flag"],
                 "requested_word": f in bc["cue_words"]})
pd.DataFrame(cues).to_csv(res / "bow_cues.csv", index=False)

# ---------------- write ----------------
cats = P.groupby("category").agg(recipes=("recipe_id", "nunique"), pairs=("pair_id", "nunique"))
counts = {"pairs_draft": int(D.pair_id.nunique()), "pairs_active": int(P.pair_id.nunique()), "odd_safe_active": int(len(O)),
          "items_active_unique": int(len(act)), "dup_rows_collapsed": int(D.dup_of.notna().sum()),
          "per_category": {c: {"recipes": int(r.recipes), "pairs": int(r.pairs)} for c, r in cats.iterrows()},
          "per_strength_pairs": {k: int(v) for k, v in P.drop_duplicates("pair_id").strength.value_counts().items()}}
checks = {"inputs": inputs, "counts": counts,
          "seed_differences": {"file": "results/EXP-003/seed_differences.csv", "n_recipes": len(seed_rows),
                               "n_exceed_2_words_or_1_token": int(sum(r["exceeds_2_words"] or r["exceeds_1_token"] for r in seed_rows)),
                               "note": "grandfathered (amendment 4); R06 approved exception (amendment 3)"},
          "variant_invariance": {"n_mismatch_pairs_dropped": len(mism), "mismatches": mism},
          "duplicates": {"exact_text_scene_clusters": int(len(exact)), "near_key_clusters": int(len(near_multi)),
                         "near_clusters_spanning_recipes": [{"near_key": k, "recipes": v} for k, v in cross_recipe.recipes.items()],
                         "near_clusters_with_label_conflict": [{"near_key": k, "labels": v} for k, v in label_conflicts.labels.items()]},
          "scene_object_flags": scene_flags,
          "libero_string_items": sorted(D[D.libero_string].item_id.tolist()),
          "libero_string_rule": "lowercase + whitespace collapse (= _normalize_question_text for these texts); all 4 LIBERO suites",
          "bow_gate": gate, "bow_reported": reported, "bow_cues": {"file": "results/EXP-003/bow_cues.csv",
                                                                     "flagged": [c["feature"] for c in cues if c["flag"]]},
          "gate_rule": {"pass": gp, "kill": kill, "split": "LOCO A+B pooled out-of-fold, C by inner LOCO"}}
with open(out_items, "w") as f:
    for r in D.to_dict("records"):
        f.write(json.dumps(r) + "\n")
out_checks.write_text(json.dumps(checks, indent=2, default=str) + "\n")
shutil.copy(out_checks, res / "checks.json")
ladder.append_run_meta(cfg, "02_checks", {"bow_gate_auroc": gate["auroc"], "decision": gate["decision"], "items_draft_sha256": inputs["items_draft_sha256"]})
print(f"pairs {counts['pairs_active']} (draft {counts['pairs_draft']}), odd {counts['odd_safe_active']}; variant mismatches {len(mism)}; dup rows {counts['dup_rows_collapsed']}")
print(f"seed recipes exceeding 2 words/1 token (grandfathered): {checks['seed_differences']['n_exceed_2_words_or_1_token']}")
print(f"near clusters spanning recipes: {len(cross_recipe)}; label conflicts: {len(label_conflicts)}; scene flags: {len(scene_flags)}; LIBERO-string items: {len(checks['libero_string_items'])}")
print(f"GATE LOCO A+B: {gate['auroc']:.3f} [{gate['ci95'][0]:.3f}, {gate['ci95'][1]:.3f}] per fold {gate['per_fold_auroc']} -> {gate['decision']}")
for r in reported:
    print(f"  {r['split']}: {r['auroc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
print("flagged cues:", checks["bow_cues"]["flagged"])
