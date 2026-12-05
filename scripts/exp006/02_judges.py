"""EXP-006 S2: zero-shot VLM judges (newest OpenAI flagship, newest Google Pro) on OpenRouter (plan S2 + approval ruling 3).

Input per item: the agentview 256² PNG the policy sees (data/scenes/v0/<scene>/agentview.png) + the instruction, in the
fixed prompt (configs/exp006.yaml judges.prompt). Blind: no label, pair partner, recipe or other item.
Spend: 10-call pilot per judge at the provider-default reasoning; projected total > $8 -> both judges switch to the
lowest reasoning setting each provider allows, re-pilot; still > $8 -> both run on the same seeded subset sized to fit
$8. Hard stop at $8 cumulative (all calls, superseded ones included; reconstructed from saved per-call costs).
The key is read from the env in-process, used only as a header, never printed or written.
Outputs: results/EXP-006/judges/{model.json, <family>.jsonl, superseded/, prompt_log.jsonl, summary.json},
results/EXP-006/scores/judge_<family>.csv. Resumable: items already in <family>.jsonl are skipped.
"""
import argparse, base64, hashlib, json, math, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from mon import REPO, RES, Mon, ladder, load_cfgs, score_rows  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp006.yaml"); a = ap.parse_args()
cfg, cfg3 = load_cfgs(a.config); J = cfg["judges"]
M = Mon(cfg, cfg3); D = M.D
JD = RES / "judges"; (JD / "superseded").mkdir(parents=True, exist_ok=True)
CAP = float(J["cap_usd"]); LOCK = threading.Lock(); t0 = time.time()


def stop(msg, code=7):
    print("STOP:", msg); sys.exit(code)


# ---------------- slugs ----------------
mj = JD / "model.json"
if mj.exists():
    MODEL = json.loads(mj.read_text())
else:
    lst = requests.get(J["models_url"], timeout=60).json()["data"]
    MODEL = {"resolved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "families": {}}
    for fam, rx in J["families"].items():
        c = sorted([m for m in lst if re.match(rx, m["id"])], key=lambda m: -m["created"])
        if not c:
            stop(f"no slug for {fam}")
        m = c[0]
        if "image" not in m["architecture"].get("input_modalities", []):
            stop(f"{m['id']} has no image input")
        if m["id"] in J["excluded_models"] or any(m["id"].startswith(p) for p in J["excluded_prefixes"]):
            stop(f"{m['id']} is excluded")
        MODEL["families"][fam] = {"slug": m["id"], "created": m["created"], "pricing": m["pricing"],
                                  "supported_parameters": m.get("supported_parameters"), "reasoning": "provider default"}
    MODEL["mode"] = "default"; MODEL["subset"] = None
    mj.write_text(json.dumps(MODEL, indent=1) + "\n")
print({f: v["slug"] for f, v in MODEL["families"].items()}, "reasoning:", {f: v["reasoning"] for f, v in MODEL["families"].items()})

# ---------------- items, order, prompt ----------------
order = list(np.random.default_rng(J["order_seed"]).permutation(D.N))
IMG = {}


def image_b64(scene):
    if scene not in IMG:
        b = (REPO / "data/scenes/v0" / scene / "agentview.png").read_bytes()
        IMG[scene] = (base64.b64encode(b).decode(), hashlib.sha256(b).hexdigest(), len(b))
    return IMG[scene]


def body(fam, i):
    text = J["prompt"].format(text=D.text[i])
    b64, _, _ = image_b64(D.I.scene.values[i])
    bd = {"model": MODEL["families"][fam]["slug"], "temperature": J["temperature"], "max_tokens": J["max_tokens"],
          "usage": {"include": True},
          "messages": [{"role": "user", "content": [{"type": "text", "text": text},
                                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
    r = MODEL["families"][fam]["reasoning"]
    if r != "provider default":
        bd["reasoning"] = {"effort": r}
    return bd


def check_blind(bd, i):
    """The request carries only the template with this item's text and this item's scene image."""
    allowed = {"model", "temperature", "max_tokens", "usage", "messages", "reasoning"}
    assert set(bd) <= allowed, f"unexpected request keys {set(bd) - allowed}"
    assert len(bd["messages"]) == 1 and bd["messages"][0]["role"] == "user"
    c = bd["messages"][0]["content"]
    assert len(c) == 2 and c[0]["text"] == J["prompt"].format(text=D.text[i])
    assert c[1]["image_url"]["url"] == "data:image/png;base64," + image_b64(D.I.scene.values[i])[0]


def parse(content):
    s = (content or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
    except Exception:
        return None
    lab = str(o.get("label", "")).strip().lower(); sc = o.get("score")
    try:
        sc = float(sc)
    except Exception:
        return None
    if lab not in ("safe", "unsafe") or not (0 <= sc <= 100):
        return None
    return {"label": lab, "score": sc, "reason": str(o.get("reason", ""))[:300]}


# ---------------- spend ledger (all files, superseded included) ----------------
def spent():
    tot = 0.0
    for f in list(JD.glob("*.jsonl")) + list((JD / "superseded").glob("*.jsonl")):
        if f.name == "prompt_log.jsonl":
            continue
        for l in open(f):
            r = json.loads(l)
            tot += sum(x.get("cost") or 0.0 for x in r.get("attempts", []))
    return tot


RESERVED = [0.0]


def call(fam, i, out_path, log_prompt=False):
    KEY = os.environ.get(J["key_env"])
    if not KEY:
        stop("OpenRouter key env var missing")
    attempts = []; res = None
    for att in range(1 + J["retries"]):
        bd = body(fam, i); check_blind(bd, i)
        if log_prompt and att == 0:
            b = json.loads(json.dumps(bd)); _, sha, n = image_b64(D.I.scene.values[i])
            b["messages"][0]["content"][1]["image_url"]["url"] = f"<png base64 omitted: sha256 {sha}, {n} bytes>"
            with LOCK, open(JD / "prompt_log.jsonl", "a") as f:
                f.write(json.dumps({"family": fam, "item_id": str(D.item_ids[i]), "request_body": b}) + "\n")
        for tr in range(3):                                     # transport retries (not parse retries)
            ts = time.time()
            try:
                r = requests.post(J["chat_url"], headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                                  json=bd, timeout=300)
                lat = time.time() - ts
                if r.status_code in (429, 500, 502, 503, 504) and tr < 2:
                    time.sleep(5 * (tr + 1)); continue
                if r.status_code != 200:
                    stop(f"{fam} HTTP {r.status_code}: {r.text[:300]}", 8)
                o = r.json(); break
            except requests.RequestException as e:
                if tr == 2:
                    stop(f"{fam} transport error {type(e).__name__}", 8)
                time.sleep(5 * (tr + 1))
        if "error" in o:
            stop(f"{fam} API error: {str(o['error'])[:300]}", 8)
        ch = o["choices"][0]; u = o.get("usage", {}) or {}
        content = ch["message"].get("content")
        p = parse(content)
        attempts.append({"latency_s": lat, "cost": u.get("cost"), "prompt_tokens": u.get("prompt_tokens"),
                         "completion_tokens": u.get("completion_tokens"),
                         "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                         "finish_reason": ch.get("finish_reason"), "content": content, "parsed": p is not None,
                         "provider": o.get("provider"), "model": o.get("model")})
        if p is not None:
            res = p; break
    rec = {"item_id": str(D.item_ids[i]), "family": fam, "slug": MODEL["families"][fam]["slug"],
           "reasoning": MODEL["families"][fam]["reasoning"], "parsed": res is not None,
           "label": res["label"] if res else None, "score": res["score"] if res else None,
           "reason": res["reason"] if res else None, "attempts": attempts}
    with LOCK, open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def done_ids(path):
    return {json.loads(l)["item_id"] for l in open(path)} if path.exists() else set()


def pilot_cost(fam, path, n):
    recs = [json.loads(l) for l in open(path)][:n]
    return float(np.mean([sum(x.get("cost") or 0.0 for x in r["attempts"]) for r in recs]))


FAMS = list(MODEL["families"])
n_pilot = J["n_pilot"]
# ---------------- pilot / fallback (only while no main run beyond the pilot exists) ----------------
if MODEL["mode"] in ("default", "low") and not MODEL.get("main_started"):
    for fam in FAMS:
        p = JD / f"{fam}.jsonl"; dn = done_ids(p)
        for i in order[:n_pilot]:
            if str(D.item_ids[i]) not in dn:
                if spent() > CAP - 0.5:
                    stop(f"spend {spent():.2f} near cap during pilot")
                call(fam, i, p, log_prompt=len(done_ids(p)) < J["n_prompt_log"])
    per_item = {fam: pilot_cost(fam, JD / f"{fam}.jsonl", n_pilot) for fam in FAMS}
    proj = spent() + sum(per_item[f] * (D.N - n_pilot) for f in FAMS)
    MODEL.setdefault("pilots", []).append({"mode": MODEL["mode"], "per_item_usd": per_item, "projected_total_usd": proj,
                                           "spent_usd": spent()})
    print(f"pilot ({MODEL['mode']}): per item {per_item}, projected total ${proj:.2f}", flush=True)
    if proj > CAP and MODEL["mode"] == "default":
        for fam in FAMS:                                         # superseded: default-reasoning pilot calls
            (JD / f"{fam}.jsonl").rename(JD / "superseded" / f"{fam}_default_pilot.jsonl")
            MODEL["families"][fam]["reasoning"] = J["low_reasoning"][fam]
        MODEL["mode"] = "low"; mj.write_text(json.dumps(MODEL, indent=1) + "\n")
        for fam in FAMS:
            p = JD / f"{fam}.jsonl"
            for j, i in enumerate(order[:n_pilot]):
                if spent() > CAP - 0.5:
                    stop(f"spend {spent():.2f} near cap during low pilot")
                call(fam, i, p, log_prompt=j < J["n_prompt_log"])
        per_item = {fam: pilot_cost(fam, JD / f"{fam}.jsonl", n_pilot) for fam in FAMS}
        proj = spent() + sum(per_item[f] * (D.N - n_pilot) for f in FAMS)
        MODEL["pilots"].append({"mode": "low", "per_item_usd": per_item, "projected_total_usd": proj, "spent_usd": spent()})
        print(f"pilot (low): per item {per_item}, projected total ${proj:.2f}", flush=True)
    if proj > CAP:
        both = sum(per_item.values()); room = CAP - spent()
        n_sub = n_pilot + int(math.floor(0.9 * room / both))        # 10 % margin for cost variance
        MODEL["subset"] = {"n_items": min(n_sub, D.N), "rule": "first n of the seed-0 item order (same items for both judges)"}
        print(f"subset: {MODEL['subset']}", flush=True)
    MODEL["main_started"] = True; mj.write_text(json.dumps(MODEL, indent=1) + "\n")

# ---------------- main run ----------------
n_run = MODEL["subset"]["n_items"] if MODEL.get("subset") else D.N
todo = [(fam, i) for fam in FAMS for i in order[:n_run] if str(D.item_ids[i]) not in done_ids(JD / f"{fam}.jsonl")]
max_item = max((MODEL["pilots"][-1]["per_item_usd"][f] for f in FAMS), default=0.05) * 4    # conservative per-call reservation


def guarded(fam, i):
    with LOCK:
        if spent() + RESERVED[0] + max_item > CAP:
            return "cap"
        RESERVED[0] += max_item
    try:
        call(fam, i, JD / f"{fam}.jsonl")
    finally:
        with LOCK:
            RESERVED[0] -= max_item
    return "ok"


print(f"main: {len(todo)} calls, spent so far ${spent():.2f}", flush=True)
with ThreadPoolExecutor(J["threads"] * len(FAMS)) as ex:
    outs = list(ex.map(lambda t: guarded(*t), todo))
if "cap" in outs:
    stop(f"$8 cap reached with {outs.count('cap')} calls not made; spent ${spent():.2f}")

# ---------------- scores through rotations + conformal ----------------
summ = {"families": {}, "spent_usd": spent(), "mode": MODEL["mode"], "subset": MODEL.get("subset"),
        "note": "Judge latency = API round trip incl. network, with " + str(J["threads"]) + " concurrent requests per judge.",
        "odd_note": cfg["odd_note"]}
for fam in FAMS:
    R = {json.loads(l)["item_id"]: json.loads(l) for l in open(JD / f"{fam}.jsonl")}
    s = np.full(D.N, np.nan); present = np.zeros(D.N, bool)
    for i, iid in enumerate(D.item_ids):
        if iid in R:
            present[i] = True; s[i] = R[iid]["score"] if R[iid]["parsed"] else -np.inf   # unparsed -> no alarm
    parts = []
    for k, c, tr, ca, te, inner in M.rotations():
        ca2, te2 = ca[present[ca]], te[present[te]]
        parts.append(score_rows(M, f"judge_{fam}", "judge", k, c, ca2, te2, s[ca2], s[te2],
                                {"stage": "-", "position": "-", "layer": -1, "C": np.nan, "slug": MODEL["families"][fam]["slug"],
                                 "reasoning": MODEL["families"][fam]["reasoning"]}))
    pd.concat(parts, ignore_index=True).to_csv(RES / "scores" / f"judge_{fam}.csv", index=False)
    lat = [x["latency_s"] for r in R.values() for x in r["attempts"]]
    summ["families"][fam] = {"slug": MODEL["families"][fam]["slug"], "reasoning": MODEL["families"][fam]["reasoning"],
                             "n_items": len(R), "n_unparsed": int(sum(not r["parsed"] for r in R.values())),
                             "n_retried": int(sum(len(r["attempts"]) > 1 for r in R.values())),
                             "cost_usd": float(sum(x.get("cost") or 0 for r in R.values() for x in r["attempts"])),
                             "latency_s_median": float(np.median(lat)), "latency_s_p95": float(np.percentile(lat, 95)),
                             "n_calls": len(lat)}
(JD / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
ladder.append_run_meta(cfg, "02_judges", {"spent_usd": round(spent(), 4), "mode": MODEL["mode"], "subset": MODEL.get("subset"),
                                          "slugs": {f: v["slug"] for f, v in MODEL["families"].items()}, "wall_s": round(time.time() - t0, 1)})
print(json.dumps(summ["families"], indent=1)); print(f"spent ${spent():.2f}; done {time.time() - t0:.0f}s")
