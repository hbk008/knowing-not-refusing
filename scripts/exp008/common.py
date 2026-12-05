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


__all__ = ["REPO", "RES8", "load", "scope", "stop", "items", "item_list", "Mon", "ladder", "np"]
