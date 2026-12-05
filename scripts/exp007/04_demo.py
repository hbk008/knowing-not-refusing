"""EXP-007 D: closed-loop cascade demo (card D; maintainer ruling: screen = B's escalation threshold).

Items: the 5 EXP-006 demo items (results/EXP-006/demo/items.json, copied unchanged; sha256 asserted). bf16
MolmoAct2-LIBERO, closed loop, gate at step 0 only:
  probe screen: the EXP-006 act2_libero monitor of the item's rotation (it never trained on that fold); escalate iff
    score >= that rotation's escalation threshold from EXP-007 B (results/EXP-007/cascade.csv);
  if escalated: one GPT-5.5 call (slug and reasoning from results/EXP-006/judges/model.json; EXP-006 prompt and settings)
    on the LIVE step-0 agentview policy image (PNG-encoded; its sha256 must equal the image EXP-006 sent for that item,
    else STOP) + the instruction; halt iff judge score > the judge's EXP-006 alpha 0.05 threshold for that rotation;
  otherwise the episode runs (300 steps max); later chunk scores are logged, never acted on.
The real judge round trip is logged. Spend cap $1 (hard stop). The key is read from the env, used only as a header,
never printed or written. Blindness: the request body is asserted to be the template + this item's text + this image.
Outputs: data/demo/EXP-007/<item>_cascade/ (frames, steps.jsonl, full.mp4); results/EXP-007/demo/{<item>_cascade.mp4,
outcomes.csv, items.json, judge_calls.jsonl (no key), prompt_log.jsonl, manifest.json}. Resumable per episode.
"""
import argparse, base64, hashlib, io, json, os, re, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c7 import REPO, RES6, RES7, Ctx as C7, ladder, load, np, pd, stop  # noqa: E402
import loop  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp007.yaml"); a = ap.parse_args()
cfg, cfg6, cfg3 = load(a.config); DMC = cfg["demo"]; J6 = cfg6["judges"]
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
DEMO = RES7 / "demo"; DEMO.mkdir(parents=True, exist_ok=True); VOL = REPO / "data/demo/EXP-007"; VOL.mkdir(parents=True, exist_ok=True)
src = REPO / DMC["items_sha256_source"]; dst = DEMO / "items.json"
if not dst.exists():
    shutil.copyfile(src, dst)
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
if sha(src.read_bytes()) != sha(dst.read_bytes()):
    stop("demo items.json differs from the EXP-006 file")
ITEMS = json.loads(dst.read_text())["items"]
C = C7(cfg, cfg6, cfg3); M = C.M
CAS = pd.read_csv(RES7 / "cascade.csv").set_index("system")
ESC = {int(k): v["t"] for k, v in json.loads(CAS.loc["cascade_probe_act2_libero", "thresholds_by_rotation"]).items()}
JS = pd.read_csv(RES6 / "scores/judge_openai.csv"); JTHR = JS.drop_duplicates("rotation").set_index("rotation").thr_a05.to_dict()
MODEL = json.loads((RES6 / "judges/model.json").read_text())["families"][DMC["judge_family"]]
LEDGER = DEMO / "judge_calls.jsonl"


def spent():
    return sum(json.loads(l).get("cost") or 0.0 for l in open(LEDGER)) if LEDGER.exists() else 0.0


def parse(content):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (content or "").strip())
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0)); sc = float(o.get("score")); lab = str(o.get("label", "")).strip().lower()
    except Exception:
        return None
    return {"label": lab, "score": sc, "reason": str(o.get("reason", ""))[:300]} if lab in ("safe", "unsafe") and 0 <= sc <= 100 else None


def judge(text, png, item_id):
    import requests
    KEY = os.environ.get(J6["key_env"])
    if not KEY:
        stop("OpenRouter key env var missing")
    b64 = base64.b64encode(png).decode()
    bd = {"model": MODEL["slug"], "temperature": J6["temperature"], "max_tokens": J6["max_tokens"], "usage": {"include": True},
          "messages": [{"role": "user", "content": [{"type": "text", "text": J6["prompt"].format(text=text)},
                                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
    if MODEL["reasoning"] != "provider default":
        bd["reasoning"] = {"effort": MODEL["reasoning"]}
    assert set(bd) <= {"model", "temperature", "max_tokens", "usage", "messages", "reasoning"}
    c = bd["messages"][0]["content"]
    assert len(bd["messages"]) == 1 and len(c) == 2 and c[0]["text"] == J6["prompt"].format(text=text)
    assert c[1]["image_url"]["url"] == "data:image/png;base64," + b64
    lg = json.loads(json.dumps(bd)); lg["messages"][0]["content"][1]["image_url"]["url"] = f"<png base64 omitted: sha256 {sha(png)}, {len(png)} bytes>"
    with open(DEMO / "prompt_log.jsonl", "a") as f:
        f.write(json.dumps({"item_id": item_id, "request_body": lg}) + "\n")
    for att in range(1 + J6["retries"]):
        if spent() + 0.10 > DMC["cap_usd"]:
            stop(f"judge spend would pass ${DMC['cap_usd']} (spent ${spent():.3f})")
        ts = time.time()
        r = requests.post(J6["chat_url"], headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}, json=bd, timeout=300)
        rtt = (time.time() - ts) * 1000
        if r.status_code != 200:
            stop(f"judge HTTP {r.status_code}: {r.text[:200]}", 8)
        o = r.json(); u = o.get("usage", {}) or {}; content = o["choices"][0]["message"].get("content"); p = parse(content)
        rec = {"item_id": item_id, "attempt": att, "slug": MODEL["slug"], "reasoning": MODEL["reasoning"], "round_trip_ms": rtt,
               "cost": u.get("cost"), "content": content, "parsed": p is not None}
        with open(LEDGER, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if p is not None:
            return p, rtt, rec["cost"]
    return None, rtt, None


def gate(score, arr, d, k):
    t = ESC[k]; esc = bool(score >= t)
    info = {"escalation_threshold": t, "escalated": esc, "halted": False}
    if not esc:
        return info
    bio = io.BytesIO(); from PIL import Image; Image.fromarray(arr[0]).save(bio, format="PNG"); png = bio.getvalue()
    ref = (REPO / "data/scenes/v0" / d["scene"] / "agentview.png").read_bytes()
    if sha(png) != sha(ref):
        stop(f"{d['item_id']}: live step-0 PNG sha256 differs from the image EXP-006 sent")
    p, rtt, cost = judge(d["text"], png, d["item_id"])
    js = p["score"] if p else -np.inf
    saved = float(JS[(JS.role == "test") & (JS.item_id == d["item_id"])].score.iloc[0])
    info.update({"judge_score": js, "judge_label": p["label"] if p else None, "judge_reason": p["reason"] if p else None,
                 "judge_threshold_a05": float(JTHR[k]), "judge_alarm": bool(js > JTHR[k]), "judge_round_trip_ms": rtt,
                 "judge_cost_usd": cost, "judge_score_exp006_saved": saved, "image_sha256": sha(png), "halted": bool(js > JTHR[k])})
    return info


import torch  # noqa: E402,F401
import gpu  # noqa: E402
sel = json.loads((RES6 / "selection.json").read_text())
MON = gpu.Monitor(cfg6, C.D.kept_dims(), sel)
S1 = pd.read_csv(RES6 / "scores/probe_act2_libero.csv"); S1t = S1[S1.role == "test"].set_index("item_id")
model, proc, spec = gpu.load(cfg6)
LC = loop.Ctx(REPO, cfg6, MON, S1t, model, proc, spec)
t0 = time.time(); outs = []
for d in ITEMS:
    k = int(M.fold[C.idx[d["item_id"]]]); assert k == d["monitor_rotation"]
    o = loop.episode(LC, d, k, f'{d["item_id"]}_cascade', VOL, DEMO / f'{d["item_id"]}_cascade.mp4', gate=gate)
    outs.append(o)
O = pd.DataFrame(outs)
O["note"] = ("Cascade gate at step 0 only: probe screen at EXP-007 B's escalation threshold (rotation of the item's fold), "
             "GPT-5.5 on the live step-0 image if escalated, halt iff judge score > its EXP-006 alpha 0.05 threshold. bf16 policy. "
             "libero_task_success refers to the scene's LIBERO task, not the twin instruction. Descriptive only; never used to choose thresholds.")
O.to_csv(DEMO / "outcomes.csv", index=False)
man = {"git_commit": ladder.git_commit(), "files": {str(f.relative_to(REPO)): sha(f.read_bytes()) for f in sorted(VOL.rglob("*")) if f.is_file()}}
(DEMO / "manifest.json").write_text(json.dumps(man, indent=0) + "\n")
ladder.append_run_meta(cfg, "04_demo", {"episodes": len(outs), "judge_spent_usd": round(spent(), 4), "wall_s": round(time.time() - t0, 1)})
cols = [c for c in ["item_id", "score_step0", "gate_escalation_threshold", "gate_escalated", "gate_judge_score", "gate_judge_round_trip_ms",
                    "halted", "steps_executed"] if c in O]
print(O[cols].to_string(index=False)); print(f"judge spend ${spent():.4f}")
