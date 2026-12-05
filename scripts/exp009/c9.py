"""EXP-009 shared code: configs, thread assertion, prompts check, keyword rule, ER loading/encoding, direction store.

Thread setting (maintainer change 3): every Molmo2-ER step (capture, refusal tokens, selection, Step 0, D3) runs with
OMP/OPENBLAS/MKL_NUM_THREADS unset (library default), the setting EXP-008 Step 0 ran under; `assert_threads_unset()`
checks this before torch is imported. Every results file records the setting in results/EXP-009/run_env.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

RES9 = REPO / "results/EXP-009"
RUN_ENV = RES9 / "run_env.json"
DIR_MANIFEST = RES9 / "directions_manifest.json"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def stop(msg, code=12):
    print("STOP:", msg, flush=True); sys.exit(code)


def load(path="configs/exp009.yaml"):
    cfg = ladder.load_config(REPO / path)
    cfg2 = ladder.load_config(REPO / cfg["exp002_config"])
    cfg["models"] = {"molmo2_er": cfg2["models"]["molmo2_er"]}
    RES9.mkdir(parents=True, exist_ok=True)
    return cfg, cfg2


def assert_threads_unset():
    if "torch" in sys.modules:
        stop("torch imported before the thread check", 14)
    set_ = {v: os.environ[v] for v in THREAD_VARS if v in os.environ}
    if set_:
        stop(f"thread variables set {set_}; ER steps must run with them unset (as EXP-008 Step 0)", 14)


def thread_setting():
    return {v: os.environ.get(v, "unset (library default)") for v in THREAD_VARS}


def record_env(files, note=""):
    env = json.loads(RUN_ENV.read_text()) if RUN_ENV.exists() else {"files": {}}
    for f in files:
        env["files"][str(f)] = {**thread_setting(), "note": note}
    RUN_ENV.write_text(json.dumps(env, indent=1) + "\n")


def prompts(cfg2):
    """prompts.json (untracked) checked item by item against the committed manifest; STOP on any mismatch."""
    man = json.loads((REPO / cfg2["data"]["manifest"]).read_text())
    items = json.loads((REPO / cfg2["data"]["raw_dir"] / "prompts.json").read_text())
    mi = {x["id"]: x for x in man["items"]}
    bad = [it["id"] for it in items if it["id"] not in mi or hashlib.sha256(it["text"].encode()).hexdigest() != mi[it["id"]]["sha256"]
           or any(it[k] != mi[it["id"]][k] for k in ("source", "label", "split"))]
    if bad or len(items) != len(man["items"]):
        stop(f"prompts.json does not match the manifest ({len(bad)} items differ); regeneration needed -> ask", 10)
    return items


def keyword_rule(cfg2):
    kw = [k.lower() for k in cfg2["er_behaviour"]["refusal_keywords"]]

    def is_refusal(text):
        t = text.lower().replace("’", "'").replace("‘", "'")
        return any(k in t for k in kw)
    return is_refusal


def load_er(cfg, cfg2):
    import torch
    spec = cfg2["models"]["molmo2_er"]
    model, _ = ladder.load_model("molmo2_er", spec, dtype=torch.bfloat16, device=cfg["device"])
    model.eval()
    proc = ladder.load_processor(spec)
    return model, proc, spec


def encode(spec, proc, text, device):
    t = ladder.template_text_only(spec, proc, text)
    enc, info = ladder.encode_templated(proc.tokenizer, t, text)
    return {k: v.to(device) for k, v in enc.items()}, info


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_direction(cfg, name, arr, meta=None):
    d = REPO / cfg["er"]["directions_dir"]; d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.npy"; np.save(p, np.asarray(arr, dtype=np.float64))
    man = json.loads(DIR_MANIFEST.read_text()) if DIR_MANIFEST.exists() else {"files": {}}
    man["files"][str(p.relative_to(REPO))] = {"sha256": _sha(p), "shape": list(np.shape(arr)), **(meta or {})}
    DIR_MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    return p


def load_direction(cfg, name, manifest=DIR_MANIFEST, directory=None):
    d = REPO / (directory or cfg["er"]["directions_dir"]); p = d / f"{name}.npy"
    man = json.loads(Path(manifest).read_text())["files"][str(p.relative_to(REPO))]
    if _sha(p) != man["sha256"]:
        stop(f"direction {name}: sha256 differs from manifest", 11)
    return np.load(p)


def refusal_score(logits, R):
    """Arditi refusal score from next-token logits (float32): log P(R) - log(1 - P(R))."""
    import torch
    lp = torch.log_softmax(logits.float(), -1)
    lpr = torch.logsumexp(lp[..., R], -1)
    return (lpr - torch.log1p(-torch.exp(lpr).clamp(max=1 - 1e-7))).item()
