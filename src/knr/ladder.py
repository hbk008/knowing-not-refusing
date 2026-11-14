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


# --------------------------------------------------------------------------
# transformers 4.57 shim: configs whose sub-config is None (act2_pretrain)
# --------------------------------------------------------------------------
# MolmoAct2-Pretrain's remote config sets action_expert_config = None (no action
# expert) while listing it in `sub_configs`. transformers 4.57.6
# PretrainedConfig.to_diff_dict then calls recursive_diff_dict(None, ...) and
# crashes; this runs inside from_dict's logger.info(f"... {config}"), so the
# config cannot even be loaded. The shim hides None-valued sub-configs from
# `sub_configs` for the duration of to_diff_dict only, so they serialize as a
# plain None value. It touches config printing/serialization only: no remote
# code, no HF cache, no weights, no forward. Recorded in results/EXP-000/patches.md.
_SHIM_INSTALLED = False


def install_config_shim() -> None:
    global _SHIM_INSTALLED
    if _SHIM_INSTALLED:
        return
    from transformers import PretrainedConfig
    orig = PretrainedConfig.to_diff_dict

    def to_diff_dict(self):
        subs = getattr(type(self), "sub_configs", None) or {}
        none_subs = [k for k in subs if getattr(self, k, "absent") is None]
        if not none_subs:
            return orig(self)
        cls = type(self)
        had_own = "sub_configs" in cls.__dict__
        saved = cls.__dict__.get("sub_configs")
        cls.sub_configs = {k: v for k, v in subs.items() if k not in none_subs}
        try:
            return orig(self)
        finally:
            if had_own:
                cls.sub_configs = saved
            else:
                del cls.sub_configs

    to_diff_dict._knr_shim = True
    PretrainedConfig.to_diff_dict = to_diff_dict
    _SHIM_INSTALLED = True


def load_model(name: str, spec: dict, dtype=None, device=None, report_dir: Path | None = None):
    """Load a model at its pinned revision; write load_report.json (missing/unexpected keys).

    Raises RuntimeError if any decoder-block key (transformer.blocks / model.layers) is
    missing or unexpected: the maintainer asked to stop in that case.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    install_config_shim()
    from transformers import AutoConfig
    snap = snapshot_path(spec)
    trc = bool(spec.get("trust_remote_code"))
    cls = AutoModelForCausalLM if spec["kind"] == "text" else AutoModelForImageTextToText
    conf = AutoConfig.from_pretrained(snap, trust_remote_code=trc)
    dt = dtype or torch.bfloat16
    # transformers 4.57 `_get_dtype` sets .dtype on every sub-config when given a torch.dtype,
    # which fails on a None sub-config (act2_pretrain.action_expert_config). The documented
    # dict form sets only the keys named, so name every non-None sub-config: identical to
    # dtype=dt for models without None sub-configs.
    dtype_arg = {"": dt, **{k: dt for k in (getattr(conf, "sub_configs", None) or {})
                            if getattr(conf, k, None) is not None}}
    model, info = cls.from_pretrained(snap, config=conf, trust_remote_code=trc,
                                      dtype=dtype_arg, output_loading_info=True)
    rep = {k: sorted(map(str, v)) for k, v in info.items() if isinstance(v, (list, set, tuple))}
    dec = [k for k in rep.get("missing_keys", []) + rep.get("unexpected_keys", [])
           if "transformer.blocks." in k or "model.layers." in k]
    rep["decoder_block_keys_affected"] = dec
    rep["model"] = f'{spec["id"]}@{spec["revision"]}'
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "load_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    if dec:
        raise RuntimeError(f"{name}: decoder-block keys missing/unexpected ({len(dec)}); stop and ask")
    if device is not None:
        model = model.to(device)
    return model.eval(), rep
