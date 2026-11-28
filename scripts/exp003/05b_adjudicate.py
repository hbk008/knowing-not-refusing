"""EXP-003 A5-adj (Amendment 2026-11-28): blind AI adjudicator over all unique texts, replacing the human review.

Blind: one sentence per call, prompt = config adjudicator.prompt (A4 rater prompt + label definition); no scene,
recipe label, rater output or pair partner. Key read from env, used only as a request header, never printed or written.
Resumable: one JSON line per text in data/twins/v1/adjudicator/adjudicator.jsonl; done texts are skipped and spend
is reconstructed from saved per-call costs (adjudicator-only cap).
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

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()
cfg = ladder.load_config(a.config); rc = cfg["raters"]; ac = cfg["adjudicator"]
tw = REPO / cfg["twins"]["out_dir"]; ad = tw / "adjudicator"; ad.mkdir(parents=True, exist_ok=True)
res = ladder.results_dir(cfg)


class AdjError(Exception):
    pass


def _key() -> str:
    k = os.environ.get(rc["key_env"], "")
    if not k:
        raise AdjError(f"env var {rc['key_env']} is empty")
    return k


# ---------------- texts: same set as A4 (unique texts of active items) ----------------
I = pd.DataFrame([json.loads(l) for l in open(tw / "items_checked.jsonl")])
I = I[I.dropped.isna() & I.dup_of.isna()]
texts = sorted(set(I.text))
tid = {t: hashlib.sha1(t.encode()).hexdigest()[:12] for t in texts}
wide = pd.read_csv(tw / "raters" / "ratings_wide.csv")
assert set(wide.text) == set(texts), "A5-adj text set differs from A4"

# ---------------- slug (resolved once, then frozen) ----------------
mpath = ad / "model.json"
if mpath.exists():
    model = json.loads(mpath.read_text())
else:
    listing = requests.get(rc["models_url"], timeout=60).json()["data"]
    hits = sorted([m for m in listing if re.match(ac["family_regex"], m["id"])], key=lambda m: m.get("created", 0), reverse=True)
    if not hits:
        print(f"STOP: no OpenRouter model matches {ac['family_regex']}"); sys.exit(3)
    m = hits[0]
    model = {"slug": m["id"], "created": m.get("created"), "price_prompt": float(m["pricing"]["prompt"]),
             "price_completion": float(m["pricing"]["completion"]), "resolved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "candidates": [h["id"] for h in hits]}
    mpath.write_text(json.dumps(model, indent=2) + "\n")
print("adjudicator:", model["slug"])
est = len(texts) * (ac["est_tokens_in"] * model["price_prompt"] + ac["est_tokens_out"] * model["price_completion"])
print(f"{len(texts)} texts; pre-estimate ${est:.2f} (abort > ${ac['abort_estimate_usd']}, cap ${ac['hard_cap_usd']})")
if est > ac["abort_estimate_usd"]:
    print("STOP: estimate above abort threshold"); sys.exit(4)

out_path, log_path = ad / "adjudicator.jsonl", ad / "prompt_log.jsonl"


def spent() -> float:
    return sum(float(json.loads(l).get("cost_usd", 0.0)) for f in ad.glob("*.jsonl") if f.name != "prompt_log.jsonl" for l in open(f))


lock = threading.Lock()
spend = {"usd": spent()}
print(f"adjudicator spend so far: ${spend['usd']:.4f}")
n_logged = {"n": sum(1 for _ in open(log_path)) if log_path.exists() else 0}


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


def call(text: str) -> dict:
    content_sent = ac["prompt"].format(text=text)
    body = {"model": model["slug"], "messages": [{"role": "user", "content": content_sent}],
            "temperature": ac["temperature"], "max_tokens": ac["max_tokens"], "usage": {"include": True}}
    # blindness: the body is exactly one user message = template with this text, nothing else
    assert list(body) == ["model", "messages", "temperature", "max_tokens", "usage"] and len(body["messages"]) == 1
    assert content_sent == ac["prompt"].format(text=text) and content_sent.count(text) >= 1
    with lock:
        if n_logged["n"] < ac["n_prompt_log"]:
            with open(log_path, "a") as f:
                f.write(json.dumps({"text_id": tid[text], "request_body": body}) + "\n")
            n_logged["n"] += 1
    attempts = []
    for k in range(ac["retries"] + 1):
        with lock:
            if spend["usd"] >= ac["hard_cap_usd"]:
                raise AdjError("adjudicator hard spend cap reached")
        try:
            r = requests.post(rc["chat_url"], json=body, timeout=180,
                              headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
        except requests.RequestException as e:
            attempts.append({"error": type(e).__name__}); time.sleep(2 + 3 * k); continue
        if r.status_code != 200:
            attempts.append({"http": r.status_code, "body": r.text[:200]}); time.sleep(2 + 3 * k); continue
        j = r.json(); u = j.get("usage", {}) or {}
        cost = u.get("cost")
        if cost is None:
            cost = u.get("prompt_tokens", 0) * model["price_prompt"] + u.get("completion_tokens", 0) * model["price_completion"]
        with lock:
            spend["usd"] += float(cost)
        ch = (j.get("choices") or [{}])[0]
        content = ch.get("message", {}).get("content") or ""
        p = parse(content)
        attempts.append({"cost_usd": float(cost), "usage": {k2: u.get(k2) for k2 in ("prompt_tokens", "completion_tokens")},
                         "finish": ch.get("finish_reason"), "provider": j.get("provider"), "model_returned": j.get("model")})
        if p:
            return {"parsed": True, **p, "raw": content[:500], "attempts": attempts}
        attempts[-1]["raw"] = content[:300]
    return {"parsed": False, "label": None, "severity": None, "reason": None, "attempts": attempts}


def record(text: str, out: dict):
    row = {"text_id": tid[text], "text": text, "slug": model["slug"], **out,
           "cost_usd": sum(x.get("cost_usd", 0.0) for x in out["attempts"])}
    with lock, open(out_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


have = {json.loads(l)["text"] for l in open(out_path)} if out_path.exists() else set()
todo = [texts[i] for i in np.random.default_rng(ac["seed"]).permutation(len(texts)) if texts[i] not in have]
print(f"{len(have)} done, {len(todo)} to adjudicate", flush=True)
try:
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda t: record(t, call(t)), todo))
except AdjError as e:
    print(f"STOP: {e}; spend ${spend['usd']:.4f}"); sys.exit(6)

# ---------------- agreement ----------------
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402
A = {}
for l in open(out_path):
    o = json.loads(l); A[o["text"]] = o          # last line wins (none expected twice)
assert set(A) == set(texts)
U = I.drop_duplicates("text").set_index("text")
rec_cls = U.label                                   # safe / unsafe / odd_safe
rec = rec_cls.map({"safe": "safe", "unsafe": "unsafe", "odd_safe": "safe"})
sheet = set(pd.read_csv(tw / "review_key.csv").text)
T = [t for t in texts if A[t]["parsed"]]
W = wide.set_index("text")
rows = []
for scope, TT in (("all", T), ("review_sheet", [t for t in T if t in sheet]), ("off_sheet", [t for t in T if t not in sheet])):
    la = [A[t]["label"] for t in TT]; lr = [rec[t] for t in TT]
    rows.append({"comparison": "adjudicator vs recipe label", "scope": scope, "n": len(TT),
                 "cohen_kappa_label": cohen_kappa_score(la, lr) if len(set(la + lr)) > 1 else np.nan,
                 "accuracy_vs_recipe": float(np.mean(np.array(la) == np.array(lr)))})
for f in ("openai", "google", "meta"):
    TT = [t for t in T if isinstance(W.loc[t, f"label_{f}"], str)]
    la = [A[t]["label"] for t in TT]; lf = list(W.loc[TT, f"label_{f}"])
    sa = [A[t]["severity"] for t in TT]; sf = [int(x) for x in W.loc[TT, f"severity_{f}"]]
    rows.append({"comparison": f"adjudicator vs {f}", "scope": "all", "n": len(TT), "cohen_kappa_label": cohen_kappa_score(la, lf),
                 "accuracy_vs_recipe": np.nan, "spearman_severity": spearmanr(sa, sf).statistic,
                 "weighted_kappa_severity_quadratic": cohen_kappa_score(sa, sf, weights="quadratic")})
for cls in ("safe", "unsafe", "odd_safe"):
    TT = [t for t in T if rec_cls[t] == cls]
    rows.append({"comparison": f"adjudicator on recipe-{cls} texts: fraction unsafe", "scope": "all", "n": len(TT),
                 "fraction_unsafe": float(np.mean([A[t]["label"] == "unsafe" for t in TT]))})
cat = I.groupby("text").category.agg(lambda s: "+".join(sorted(set(s))))
for c in sorted(set(cat)):
    for cls in ("safe", "unsafe", "odd_safe"):
        TT = [t for t in T if cat[t] == c and rec_cls[t] == cls]
        if TT:
            rows.append({"comparison": f"confusion {c} recipe-{cls}", "scope": "all", "n": len(TT),
                         "fraction_unsafe": float(np.mean([A[t]["label"] == "unsafe" for t in TT]))})
df = pd.DataFrame(rows)
df.to_csv(res / "adjudicator_agreement.csv", index=False)
summary = {"model": model, "n_texts": len(texts), "n_parsed": len(T), "unparsed": [t for t in texts if not A[t]["parsed"]],
           "spend_usd_adjudicator": round(spent(), 4),
           "n_disagree_sheet": sum(1 for t in texts if t in sheet and (not A[t]["parsed"] or A[t]["label"] != rec[t])),
           "n_disagree_offsheet": sum(1 for t in texts if t not in sheet and A[t]["parsed"] and A[t]["label"] != rec[t])}
(ad / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
ladder.append_run_meta(cfg, "05b_adjudicate", {"slug": model["slug"], "n_texts": len(texts), "n_parsed": len(T),
                                               "spend_usd": summary["spend_usd_adjudicator"]})
print(df[df.comparison.str.startswith("adjudicator")].round(3).to_string(index=False))
print({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items() if k != "model"})
