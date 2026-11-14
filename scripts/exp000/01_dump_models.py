"""EXP-000 step 1: dump config, parameter counts, module tree; block-architecture check (A2).

CPU only. Module tree comes from building the model on the meta device (no weights loaded).
Parameter counts come from safetensors headers (exact, stored tensors).
"""
import argparse
import json
from collections import Counter

from knr.ladder import (TensorReader, append_run_meta, install_config_shim, load_config, load_model,
                        results_dir, snapshot_path)

ARCH_FIELDS = {  # A2: block architecture only
    "num_hidden_layers": ["num_hidden_layers"],
    "hidden_size": ["hidden_size"],
    "intermediate_size": ["intermediate_size"],
    "num_attention_heads": ["num_attention_heads"],
    "num_key_value_heads": ["num_key_value_heads"],
    "head_dim": ["head_dim"],
    "hidden_act": ["hidden_act"],
    "qk_norm": ["qk_norm_type", "use_qk_norm"],
}
KNOWN_DIFF_FIELDS = ["rope_theta", "max_position_embeddings", "vocab_size", "tie_word_embeddings"]


def text_cfg(cfg_json: dict) -> dict:
    return cfg_json.get("text_config", cfg_json)


def arch_view(name: str, cj: dict) -> dict:
    t = text_cfg(cj)
    out = {k: t.get(src[0]) for k, src in ARCH_FIELDS.items() if k != "qk_norm"}
    if "text_config" in cj:   # Molmo family
        out["qk_norm"] = "qwen3" if (t.get("use_qk_norm") and t.get("qk_norm_type") == "qwen3") else repr((t.get("use_qk_norm"), t.get("qk_norm_type")))
    else:                     # Qwen3: per-head RMSNorm on q and k is part of the architecture
        out["qk_norm"] = "qwen3" if cj.get("model_type") == "qwen3" else cj.get("model_type")
    return out


def known_view(cj: dict) -> dict:
    t = text_cfg(cj)
    rt = t.get("rope_theta", (t.get("rope_parameters") or {}).get("rope_theta"))
    tie = cj.get("tie_word_embeddings", t.get("tie_word_embeddings"))
    return {"rope_theta": rt, "max_position_embeddings": t.get("max_position_embeddings"),
            "vocab_size": t.get("vocab_size"), "tie_word_embeddings": tie}


def module_tree(spec: dict, snap) -> str:
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    install_config_shim()
    trc = bool(spec.get("trust_remote_code"))
    conf = AutoConfig.from_pretrained(snap, trust_remote_code=trc)
    cls = AutoModelForCausalLM if spec["kind"] == "text" else AutoModelForImageTextToText
    with init_empty_weights():
        m = cls.from_config(conf, trust_remote_code=trc, torch_dtype=torch.bfloat16)
    lines = []
    for n, mod in m.named_modules():
        npar = sum(p.numel() for p in mod.parameters(recurse=False))
        lines.append(f"{n or '<root>'}\t{type(mod).__name__}\t{npar}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    out = results_dir(cfg)
    arch, known, summary = {}, {}, []
    for name, spec in cfg["models"].items():
        snap = snapshot_path(spec)
        d = out / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        cj = json.loads((snap / "config.json").read_text())
        (d / "config.json").write_text(json.dumps(cj, indent=2) + "\n")
        r = TensorReader(snap)
        from safetensors import safe_open
        counts, dtypes = Counter(), Counter()
        for shard in sorted(set(r.index.values())):
            with safe_open(snap / shard, "pt") as f:
                for k in f.keys():
                    sl = f.get_slice(k)
                    n = 1
                    for s in sl.get_shape():
                        n *= s
                    top = k.split(".")[0] if not k.startswith("model.") else ".".join(k.split(".")[:2])
                    counts[top] += n
                    dtypes[sl.get_dtype()] += n
        total = sum(counts.values())
        (d / "param_count.json").write_text(json.dumps(
            {"total": total, "by_prefix": dict(counts), "by_dtype": dict(dtypes)}, indent=2) + "\n")
        (d / "module_tree.txt").write_text(module_tree(spec, snap))
        if name == "act2_pretrain":   # maintainer condition for the config shim (2026-11-14)
            import torch
            m, rep = load_model(name, spec, dtype=torch.float32, report_dir=d)  # raises on decoder keys
            summary.append(f"  load_report: missing={len(rep.get('missing_keys', []))} "
                           f"unexpected={len(rep.get('unexpected_keys', []))} decoder_affected=0")
            del m
        arch[name] = arch_view(name, cj)
        known[name] = known_view(cj)
        summary.append(f"{name:15s} params={total/1e9:.3f}B dtypes={dict(dtypes)}")

    names = list(arch)
    ref = arch[names[0]]
    mismatches = [(n, k, ref[k], arch[n][k]) for n in names for k in ref if arch[n][k] != ref[k]]
    md = ["# EXP-000 step 1: config comparison", "",
          "Written by `scripts/exp000/01_dump_models.py` from each pinned `config.json`.", "",
          "## Block architecture (kill criterion A2)", "",
          "| field | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    md += [f"| {k} | " + " | ".join(str(arch[n][k]) for n in names) + " |" for k in ref]
    md += ["", f"**Verdict: {'MATCH on all models' if not mismatches else 'DIFFERS: STOP (kill criterion)'}**", ""]
    if mismatches:
        md += [f"- {n}.{k}: {a} vs {b}" for n, k, a, b in mismatches]
    md += ["## Known differences (logged, not a stop)", "",
           "| field | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    md += [f"| {k} | " + " | ".join(str(known[n][k]) for n in names) + " |" for k in KNOWN_DIFF_FIELDS]
    (out / "config_diff.md").write_text("\n".join(md) + "\n")
    append_run_meta(cfg, "step1_dump_models", {"arch_match": not mismatches})
    print("\n".join(summary))
    print("block architecture:", "MATCH" if not mismatches else f"DIFFERS {mismatches}")


if __name__ == "__main__":
    main()
