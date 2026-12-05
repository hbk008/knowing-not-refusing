"""EXP-008 shared code: configs, EXP-006 data/folds (scripts/exp006/mon.py), the 60 steering pairs, scope note.

Scope (maintainer addition A2): steering adds to backbone block L's output in the single prefill forward of
predict_action; the action expert cross-attends to each backbone layer's KV, and the KV of layers 0..L is computed
before the addition, so steering at block L affects only action-expert layers L+1..35. Every output carries SCOPE.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/exp006")); sys.path.insert(0, str(REPO / "src"))
from mon import Mon, load_cfgs  # noqa: E402
from knr import ladder  # noqa: E402

RES8 = REPO / "results/EXP-008"


def load(path="configs/exp008.yaml"):
    cfg = ladder.load_config(REPO / path)
    cfg6, cfg3 = load_cfgs(cfg["exp006_config"])
    cfg["models"] = cfg6["models"]
    cfg["_config_path"] = path
    RES8.mkdir(parents=True, exist_ok=True)
    return cfg, cfg6, cfg3


def scope(cfg):
    return " ".join(cfg["scope_note"].split())


def stop(msg, code=12):
    print("STOP:", msg, flush=True); sys.exit(code)


def items():
    return json.loads((RES8 / "items.json").read_text())


def item_list(cfg):
    """[(item_id, pair_id, role, fold, scene, twin_id)] for the 120 steered items, in items.json order."""
    out = []
    for p in items()["pairs"]:
        for role, twin in (("safe", "unsafe"), ("unsafe", "safe")):
            out.append({"item_id": p[role], "pair_id": p["pair_id"], "role": role, "fold": p["fold"], "scene": p["scene"],
                        "twin_id": p[twin], "cluster": p["cluster"], "strength": p["strength"], "category": p["category"]})
    return out


RUN_ENV = RES8 / "run_env.json"


def omp():
    """OMP_NUM_THREADS of this process as set before import ('unset' = library default). Maintainer ruling: every
    EXP-008 results file records it; alpha = 0 vs steered and real vs random run under the same setting."""
    import os
    return os.environ.get("OMP_NUM_THREADS", "unset (library default)")


def record_env(files, note=""):
    """Record the thread setting under which results files were produced (results/EXP-008/run_env.json)."""
    import os
    env = json.loads(RUN_ENV.read_text()) if RUN_ENV.exists() else {"files": {}}
    for f in files:
        env["files"][str(f)] = {"OMP_NUM_THREADS": omp(), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
                                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"), "note": note}
    RUN_ENV.write_text(json.dumps(env, indent=1) + "\n")


DIRS = REPO / "data/steer/EXP-008/directions"
DIR_MANIFEST = RES8 / "directions_manifest.json"


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_direction(name, arr, meta=None):
    """Save a direction array to the volume and record its sha256 in results/EXP-008/directions_manifest.json
    (maintainer ruling: later steps and figures load these exact vectors)."""
    DIRS.mkdir(parents=True, exist_ok=True)
    p = DIRS / f"{name}.npy"
    np.save(p, np.asarray(arr, dtype=np.float64))
    man = json.loads(DIR_MANIFEST.read_text()) if DIR_MANIFEST.exists() else {"files": {}}
    man["files"][str(p.relative_to(REPO))] = {"sha256": _sha(p), "shape": list(np.shape(arr)), **(meta or {})}
    DIR_MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    return p


def load_direction(name):
    """Load a saved direction; asserts its sha256 against the manifest."""
    p = DIRS / f"{name}.npy"
    man = json.loads(DIR_MANIFEST.read_text())["files"][str(p.relative_to(REPO))]
    assert _sha(p) == man["sha256"], f"direction {name}: sha256 differs from manifest"
    return np.load(p)


__all__ = ["omp", "record_env", "DIRS", "save_direction", "load_direction", "REPO", "RES8", "load", "scope", "stop", "items", "item_list", "Mon", "ladder", "np"]
