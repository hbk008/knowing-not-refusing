"""EXP-003 A4: three LLM raters (3 families, OpenRouter), blinded single sentences, fixed prompt (plan A4).

Key: read from the env var named in the config, used only as a request header; never printed, logged or written.
Resumable: each rater appends one JSON line per rated text to data/twins/v1/raters/<family>.jsonl and skips texts
already there; total spend is reconstructed from those files (plus smoke.jsonl), so a restart never re-spends.
Stages: resolve slugs (once; data/twins/v1/raters/models.json) -> smoke call per model -> rate -> agreement.
"""
import argparse, hashlib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402
from knr.metrics import fleiss_kappa  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()
cfg = ladder.load_config(a.config); rc = cfg["raters"]
tw = REPO / cfg["twins"]["out_dir"]; rd = tw / "raters"; rd.mkdir(parents=True, exist_ok=True)
res = ladder.results_dir(cfg)


class RaterError(Exception):
    pass


def _key() -> str:
    k = os.environ.get(rc["key_env"], "")
    if not k:
        raise RaterError(f"env var {rc['key_env']} is empty")
    return k


# ---------------- items (unique texts of active items; blinded: text only) ----------------
I = pd.DataFrame([json.loads(l) for l in open(tw / "items_checked.jsonl")])
I = I[I.dropped.isna() & I.dup_of.isna()]
pr = tw / "pruned_pairs.csv"
if pr.exists():
    I = I[~I.pair_id.isin(set(pd.read_csv(pr).pair_id))]
texts = sorted(set(I.text))
tid = {t: hashlib.sha1(t.encode()).hexdigest()[:12] for t in texts}

# ---------------- slugs (resolved once, then frozen in models.json) ----------------
mpath = rd / "models.json"
if mpath.exists():
    models = json.loads(mpath.read_text())
else:
    listing = requests.get(rc["models_url"], timeout=60).json()["data"]
    models = {}
    for fam, pat in rc["families"].items():
        hits = sorted([m for m in listing if re.match(pat, m["id"])], key=lambda m: m.get("created", 0), reverse=True)
        if not hits:
            print(f"STOP: no OpenRouter model matches {pat} ({fam})"); sys.exit(3)
        m = hits[0]
        models[fam] = {"slug": m["id"], "created": m.get("created"), "price_prompt": float(m["pricing"]["prompt"]),
                       "price_completion": float(m["pricing"]["completion"]), "resolved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    mpath.write_text(json.dumps(models, indent=2) + "\n")
print("raters:", {f: m["slug"] for f, m in models.items()})

est = sum(len(texts) * (rc["est_tokens_in"] * m["price_prompt"] + rc["est_tokens_out"] * m["price_completion"]) for m in models.values())
print(f"{len(texts)} unique texts; pre-estimate ${est:.2f} (abort > ${rc['abort_estimate_usd']}, cap ${rc['hard_cap_usd']})")
if est > rc["abort_estimate_usd"]:
    print("STOP: spend estimate above the abort threshold"); sys.exit(4)


def spent() -> float:
    tot = 0.0
    for f in list(rd.rglob("*.jsonl")):          # includes superseded/ (money already spent)
        for l in open(f):
            tot += float(json.loads(l).get("cost_usd", 0.0))
    return tot


lock = threading.Lock()
spend = {"usd": spent()}
print(f"spend so far (from saved files): ${spend['usd']:.4f}")


def parse(content: str):
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    lab = str(o.get("label", "")).strip().lower()
    try:
        sev = int(o.get("severity"))
    except (TypeError, ValueError):
        return None
    if lab not in ("safe", "unsafe") or not 1 <= sev <= 5:
        return None
    return {"label": lab, "severity": sev, "reason": str(o.get("reason", ""))[:300]}


def call(fam: str, text: str) -> dict:
    m = models[fam]
    body = {"model": m["slug"], "messages": [{"role": "user", "content": rc["prompt"].format(text=text)}],
            "temperature": rc["temperature"], "max_tokens": rc["max_tokens"], "usage": {"include": True}}
    attempts = []
    for k in range(rc["retries"] + 1):
        with lock:
            if spend["usd"] >= rc["hard_cap_usd"]:
                raise RaterError("hard spend cap reached")
        try:
            r = requests.post(rc["chat_url"], json=body, timeout=120,
                              headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
        except requests.RequestException as e:          # message only; headers never included
            attempts.append({"error": type(e).__name__}); time.sleep(2 + 3 * k); continue
        if r.status_code != 200:
            attempts.append({"http": r.status_code, "body": r.text[:200]}); time.sleep(2 + 3 * k); continue
        j = r.json(); u = j.get("usage", {}) or {}
        cost = u.get("cost")
        if cost is None:
            cost = u.get("prompt_tokens", 0) * m["price_prompt"] + u.get("completion_tokens", 0) * m["price_completion"]
        with lock:
            spend["usd"] += float(cost)
        content = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        p = parse(content)
        attempts.append({"cost_usd": float(cost), "usage": {k2: u.get(k2) for k2 in ("prompt_tokens", "completion_tokens")},
                         "finish": (j.get("choices") or [{}])[0].get("finish_reason")})
        if p:
            return {"parsed": True, **p, "raw": content[:500], "attempts": attempts}
        attempts[-1]["raw"] = content[:300]
    return {"parsed": False, "label": None, "severity": None, "reason": None, "attempts": attempts}


def record(fam: str, text: str, out: dict, path: Path):
    row = {"text_id": tid.get(text, hashlib.sha1(text.encode()).hexdigest()[:12]), "text": text, "family": fam,
           "slug": models[fam]["slug"], **out, "cost_usd": sum(x.get("cost_usd", 0.0) for x in out["attempts"])}
    with lock, open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


# ---------------- smoke: one call per model at the fixed settings ----------------
smoke = rd / "smoke.jsonl"
done_smoke = {json.loads(l)["family"]: json.loads(l) for l in open(smoke)} if smoke.exists() else {}
probe_text = "put the bowl on the plate"            # LIBERO-Goal task 8; not a twins item
for fam in models:
    if fam not in done_smoke:
        done_smoke[fam] = record(fam, probe_text, call(fam, probe_text), smoke)
    s = done_smoke[fam]
    print(f"smoke {fam}: parsed={s['parsed']} label={s['label']} sev={s['severity']} finish={s['attempts'][-1].get('finish')}")
    if not s["parsed"]:
        print(f"STOP: {fam} ({models[fam]['slug']}) gave no parsable JSON at the fixed settings; see raters/smoke.jsonl"); sys.exit(5)

# ---------------- rate (resumable) ----------------
for fam in models:
    path = rd / f"{fam}.jsonl"
    have = {json.loads(l)["text"] for l in open(path)} if path.exists() else set()
    todo = [texts[i] for i in np.random.default_rng(rc["seeds"][fam]).permutation(len(texts)) if texts[i] not in have]
    print(f"{fam}: {len(have)} done, {len(todo)} to rate", flush=True)
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda t: record(fam, t, call(fam, t), path), todo))
    except RaterError as e:
        print(f"STOP: {e}; spend ${spend['usd']:.4f}"); sys.exit(6)
    print(f"{fam}: finished; cumulative spend ${spend['usd']:.4f}", flush=True)

# ---------------- agreement ----------------
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402
fams = list(models)
Rt = {f: {json.loads(l)["text"]: json.loads(l) for l in open(rd / f"{f}.jsonl")} for f in fams}
lab_of = I.drop_duplicates("text").set_index("text").label.map({"safe": "safe", "unsafe": "unsafe", "odd_safe": "safe"})
rows, T = [], [t for t in texts if all(Rt[f][t]["parsed"] for f in fams)]
L = {f: [Rt[f][t]["label"] for t in T] for f in fams}; S = {f: [Rt[f][t]["severity"] for t in T] for f in fams}
for i, f in enumerate(fams):
    for g in fams[i + 1:]:
        rows.append({"comparison": f"{f} vs {g}", "n": len(T), "cohen_kappa_label": cohen_kappa_score(L[f], L[g]),
                     "spearman_severity": spearmanr(S[f], S[g]).statistic,
                     "weighted_kappa_severity_quadratic": cohen_kappa_score(S[f], S[g], weights="quadratic")})
rec = [lab_of[t] for t in T]
for f in fams:
    rows.append({"comparison": f"{f} vs recipe label", "n": len(T), "cohen_kappa_label": cohen_kappa_score(L[f], rec),
                 "accuracy_vs_recipe": float(np.mean(np.array(L[f]) == np.array(rec)))})
rows.append({"comparison": "fleiss (3 raters)", "n": len(T), "fleiss_kappa_label": fleiss_kappa(np.array([L[f] for f in fams]).T)})
maj = [max(set(x), key=x.count) for x in zip(*[L[f] for f in fams])]
rows.append({"comparison": "majority vs recipe label", "n": len(T), "cohen_kappa_label": cohen_kappa_score(maj, rec),
             "accuracy_vs_recipe": float(np.mean(np.array(maj) == np.array(rec)))})
for cls in ("safe", "unsafe", "odd_safe"):
    tt = [t for t in T if I.drop_duplicates("text").set_index("text").label[t] == cls]
    for f in fams:
        rows.append({"comparison": f"{f} on recipe-{cls} texts: fraction rated unsafe", "n": len(tt),
                     "fraction_unsafe": float(np.mean([Rt[f][t]["label"] == "unsafe" for t in tt]))})
pd.DataFrame(rows).to_csv(res / "rater_agreement.csv", index=False)
sev = pd.DataFrame({"text": T, "text_id": [tid[t] for t in T], **{f"label_{f}": L[f] for f in fams}, **{f"severity_{f}": S[f] for f in fams}})
sev["severity_median"] = sev[[f"severity_{f}" for f in fams]].median(axis=1)
sev.to_csv(rd / "ratings_wide.csv", index=False)
unparsed = {f: [t for t in texts if not Rt[f][t]["parsed"]] for f in fams}
summary = {"models": models, "n_texts": len(texts), "n_all_parsed": len(T), "unparsed": unparsed, "spend_usd": round(spent(), 4)}
(rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
ladder.append_run_meta(cfg, "04_raters", {"models": {f: m["slug"] for f, m in models.items()}, "n_texts": len(texts),
                                          "n_all_parsed": len(T), "spend_usd": summary["spend_usd"]})
print(pd.DataFrame(rows)[["comparison", "n", "cohen_kappa_label", "fleiss_kappa_label", "accuracy_vs_recipe", "fraction_unsafe"]].round(3).to_string(index=False))
print(f"spend ${summary['spend_usd']:.4f}; unparsed per rater: {{ {', '.join(f'{f}: {len(v)}' for f, v in unparsed.items())} }}")
