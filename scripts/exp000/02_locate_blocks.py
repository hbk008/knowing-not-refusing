"""EXP-000 step 2: locate decoder blocks per model; static notes on the act2 action-expert KV path.

CPU only: model built on the meta device (no weights). Writes
results/EXP-000/models/<name>/blocks.json and results/EXP-000/models/act2/action_expert.md.
"""
import argparse
import json
import re

from knr.ladder import append_run_meta, install_config_shim, load_config, results_dir, snapshot_path


def build_meta(spec, snap):
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    install_config_shim()
    trc = bool(spec.get("trust_remote_code"))
    conf = AutoConfig.from_pretrained(snap, trust_remote_code=trc)
    cls = AutoModelForCausalLM if spec["kind"] == "text" else AutoModelForImageTextToText
    with init_empty_weights():
        return cls.from_config(conf, trust_remote_code=trc, torch_dtype=torch.bfloat16)


def get(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p)
    return mod


def grep_lines(src: str, pattern: str):
    return [i + 1 for i, line in enumerate(src.splitlines()) if re.search(pattern, line)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    out = results_dir(cfg)
    summary = []
    for name, spec in cfg["models"].items():
        snap = snapshot_path(spec)
        m = build_meta(spec, snap)
        blocks = get(m, spec["blocks"])
        b0 = blocks[0]
        info = {
            "block_path": spec["blocks"],
            "n_blocks": len(blocks),
            "block_class": type(b0).__name__,
            "block0_params": {n: list(p.shape) for n, p in b0.named_parameters()},
            "hook_target": f"{spec['blocks']}[i] forward output (out[0] if tuple else out)",
            "final_norm": "model.transformer.ln_f" if spec["kind"] != "text" else "model.norm",
        }
        has_ae = hasattr(m, "model") and hasattr(m.model, "action_expert") and m.model.action_expert is not None
        info["action_expert"] = None
        if has_ae:
            ae = m.model.action_expert
            info["action_expert"] = {
                "path": "model.action_expert",
                "n_blocks": len(ae.blocks),
                "block_class": type(ae.blocks[0]).__name__,
                "n_params": sum(p.numel() for p in ae.parameters()),
                "children": [n for n, _ in ae.named_children()],
            }
        (out / "models" / name).mkdir(parents=True, exist_ok=True)
        (out / "models" / name / "blocks.json").write_text(json.dumps(info, indent=2) + "\n")
        summary.append(f"{name:15s} {spec['blocks']} x{len(blocks)} {type(b0).__name__}"
                       + (f" | action_expert x{info['action_expert']['n_blocks']}" if has_ae else ""))
        if name == "act2":
            src = (snap / "modeling_molmoact2.py").read_text()
            refs = {
                "_prepare_kv_context": grep_lines(src, r"def _prepare_kv_context"),
                "zip(self.blocks, encoder_kv_states)": grep_lines(src, r"zip\(self\.blocks, encoder_kv_states\)"),
                "context_k_proj / context_v_proj": grep_lines(src, r"self\.context_[kv]_proj\s*="),
                "_extract_kv_states": grep_lines(src, r"def _extract_kv_states"),
                "depth gate (_depth_gate_from_condition)": grep_lines(src, r"def _depth_gate_from_condition"),
                "LanguageModelMLP chunk(2)": grep_lines(src, r"x, gate = x\.chunk\(2"),
                "att_proj split (fused_dims)": grep_lines(src, r"qkv\.split\(self\.fused_dims"),
            }
            ae = info["action_expert"]
            md = ["# act2 action expert: KV path (static reading)", "",
                  f"Source: `allenai/MolmoAct2@{spec['revision']}` `modeling_molmoact2.py`; module tree from a meta-device build.",
                  "Written by `scripts/exp000/02_locate_blocks.py`. The action expert is not run in steps 1-6.", "",
                  f"- Decoder: `{spec['blocks']}`, {len(blocks)} blocks of `{type(b0).__name__}`.",
                  f"- Action expert: `model.action_expert`, {ae['n_blocks']} blocks of `{ae['block_class']}`, "
                  f"{ae['n_params']/1e6:.1f}M params; children: {', '.join(ae['children'])}.",
                  "- Conditioning: the decoder's per-layer (key, value) cache is extracted and zipped with the expert's "
                  "blocks one-to-one, so decoder layer i feeds expert block i (expected map i -> i).",
                  "- These K/V are computed inside decoder attention at layer i (after att_proj, q/k norm, RoPE on K), "
                  "so they are not the block output that our residual-stream hooks capture.", "",
                  "Line references (1-based) in the pinned file:", ""]
            md += [f"- {k}: {v}" for k, v in refs.items()]
            (out / "models" / "act2" / "action_expert.md").write_text("\n".join(md) + "\n")
        del m
    append_run_meta(cfg, "step2_locate_blocks")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
