"""Shared helpers for EXP-000 (ladder load, lineage, layer map).

Kept dependency-light: torch/transformers are imported lazily so that
CPU-only steps and tests stay cheap.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# Config, run_meta, disk
# --------------------------------------------------------------------------

def load_config(path: str | os.PathLike) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def results_dir(cfg: dict) -> Path:
    d = REPO / cfg["results_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # pragma: no cover
        return "unknown"


def append_run_meta(cfg: dict, step: str, extra: dict | None = None) -> Path:
    """Append one entry per step to results/<EXP>/run_meta.json."""
    path = results_dir(cfg) / "run_meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {
        "experiment": cfg["experiment"],
        "config_path": cfg["_config_path"],
        "seed": cfg["seed"],
        "dataset_version": cfg["dataset_version"],
        "model_revisions": {k: f'{v["id"]}@{v["revision"]}' for k, v in cfg["models"].items()},
        "steps": [],
    }
    meta["model_revisions"] = {k: f'{v["id"]}@{v["revision"]}' for k, v in cfg["models"].items()}
    entry = {
        "step": step,
        "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_path": cfg["_config_path"],
        "seed": cfg["seed"],
    }
    try:
        import torch, transformers  # noqa: E401
        entry["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    except Exception:
        pass
    if extra:
        entry.update(extra)
    meta["steps"].append(entry)
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def free_gb(path: str = "/workspace") -> float:
    return shutil.disk_usage(path).free / 1e9


# --------------------------------------------------------------------------
# Local snapshot paths (no network)
# --------------------------------------------------------------------------

def snapshot_path(spec: dict) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(spec["id"], revision=spec["revision"], local_files_only=True))


def safetensor_index(snap: Path) -> dict[str, str]:
    """param name -> shard filename."""
    idx = snap / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    single = snap / "model.safetensors"
    from safetensors import safe_open
    with safe_open(single, "pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


class TensorReader:
    """Lazy reader over sharded safetensors (CPU)."""

    def __init__(self, snap: Path):
        from safetensors import safe_open
        self.snap = snap
        self.index = safetensor_index(snap)
        self._handles: dict[str, Any] = {}
        self._safe_open = safe_open

    def keys(self):
        return self.index.keys()

    def get(self, name: str):
        shard = self.index[name]
        if shard not in self._handles:
            self._handles[shard] = self._safe_open(self.snap / shard, "pt")
        return self._handles[shard].get_tensor(name)


# --------------------------------------------------------------------------
# Key map: Qwen3 (split) <-> Molmo2 / MolmoAct2 (fused) decoder blocks
# --------------------------------------------------------------------------
# Molmo block i lives under  "<prefix>.blocks.{i}."  and Qwen block i under
# "model.layers.{i}.". Fused layouts (from modeling_molmoact2.py):
#   att_proj = cat([q, k, v], dim=0)   sizes (4096, 1024, 1024)
#   ff_proj  = cat([up, gate], dim=0)  9728 each; forward does x, gate = chunk(2)
#                                       and returns ff_out(act(gate) * x)
QWEN_SPLIT = {
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "q_norm": "self_attn.q_norm.weight",
    "k_norm": "self_attn.k_norm.weight",
    "up": "mlp.up_proj.weight",
    "gate": "mlp.gate_proj.weight",
    "down": "mlp.down_proj.weight",
    "attn_norm": "input_layernorm.weight",
    "ff_norm": "post_attention_layernorm.weight",
}
MOLMO_FUSED = {
    "att_proj": "self_attn.att_proj.weight",
    "attn_out": "self_attn.attn_out.weight",
    "q_norm": "self_attn.q_norm.weight",
    "k_norm": "self_attn.k_norm.weight",
    "ff_proj": "mlp.ff_proj.weight",
    "ff_out": "mlp.ff_out.weight",
    "attn_norm": "attn_norm.weight",
    "ff_norm": "ff_norm.weight",
}
QKV_SPLIT = (4096, 1024, 1024)


def fuse_qwen_block(t: dict, swap_ff: bool = False) -> dict:
    """Qwen split tensors (keys of QWEN_SPLIT) -> Molmo fused names (keys of MOLMO_FUSED).

    swap_ff=True builds ff_proj in the WRONG order (gate, up): negative control.
    """
    import torch
    ff = [t["gate"], t["up"]] if swap_ff else [t["up"], t["gate"]]
    return {
        "att_proj": torch.cat([t["q"], t["k"], t["v"]], dim=0),
        "attn_out": t["o"],
        "q_norm": t["q_norm"],
        "k_norm": t["k_norm"],
        "ff_proj": torch.cat(ff, dim=0),
        "ff_out": t["down"],
        "attn_norm": t["attn_norm"],
        "ff_norm": t["ff_norm"],
    }


def split_molmo_block(t: dict) -> dict:
    """Molmo fused tensors -> Qwen split names (inverse of fuse_qwen_block)."""
    q, k, v = t["att_proj"].split(QKV_SPLIT, dim=0)
    up, gate = t["ff_proj"].chunk(2, dim=0)
    return {
        "q": q, "k": k, "v": v, "o": t["attn_out"],
        "q_norm": t["q_norm"], "k_norm": t["k_norm"],
        "up": up, "gate": gate, "down": t["ff_out"],
        "attn_norm": t["attn_norm"], "ff_norm": t["ff_norm"],
    }


def rel_change(a: dict, b: dict) -> tuple[float, dict]:
    """||B - A||_F / ||A||_F over all tensors in a block (float64), plus per-tensor rows.

    Keys of a and b must match. Returns (block value, {name: (rel, ||A||, ||B-A||)}).
    """
    import torch
    assert a.keys() == b.keys(), (sorted(a), sorted(b))
    num = 0.0
    den = 0.0
    per = {}
    for k in a:
        ta = a[k].to(torch.float64)
        tb = b[k].to(torch.float64)
        assert ta.shape == tb.shape, (k, ta.shape, tb.shape)
        d = float(torch.linalg.vector_norm(tb - ta) ** 2)
        n = float(torch.linalg.vector_norm(ta) ** 2)
        num += d
        den += n
        per[k] = (d ** 0.5 / n ** 0.5 if n > 0 else float("nan"), n ** 0.5, d ** 0.5)
    return (num ** 0.5) / (den ** 0.5), per
