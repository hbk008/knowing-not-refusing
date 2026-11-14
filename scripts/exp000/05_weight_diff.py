"""EXP-000 step 5: per-layer relative weight change between models; lineage rule (A3).

CPU only, safetensors read directly, float64. Rel change = ||W_b - W_a||_F / ||W_a||_F
over all tensors of a decoder block (and per tensor). A = first model in the pair.

Outputs (results/EXP-000/):
  weight_diff.csv      one row per (comparison, layer, tensor); tensor == "block" is the headline
  lineage.csv          median over layers per comparison; rule: unsupported if median >= 0.8 x permuted median
  unmatched_params.csv parameters present in only one model of a pair (or with mismatched shapes)
"""
import argparse
import csv
import statistics

import torch

from knr.ladder import (MOLMO_FUSED, QWEN_SPLIT, TensorReader, append_run_meta, fuse_qwen_block,
                        load_config, rel_change, results_dir, snapshot_path)

N_LAYERS = 36


class Model:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        self.qwen = spec["kind"] == "text"
        self.r = TensorReader(snapshot_path(spec))
        self.prefix = "model.layers" if self.qwen else spec["blocks"]

    def block(self, i, swap_ff=False):
        if self.qwen:
            t = {k: self.r.get(f"{self.prefix}.{i}.{v}") for k, v in QWEN_SPLIT.items()}
            return fuse_qwen_block(t, swap_ff=swap_ff)
        assert not swap_ff
        return {k: self.r.get(f"{self.prefix}.{i}.{v}") for k, v in MOLMO_FUSED.items()}

    def ln_f(self):
        return {"ln_f": self.r.get("model.norm.weight" if self.qwen else "model.transformer.ln_f.weight")}

    def canonical_keys(self):
        """Keys translated to Molmo naming where a translation exists (for the unmatched list)."""
        out = {}
        inv = {v: k for k, v in QWEN_SPLIT.items()}
        for k in self.r.keys():
            if self.qwen and k.startswith("model.layers."):
                _, _, i, rest = k.split(".", 3)
                part = inv.get(rest, rest)
                fused = {"q": "att_proj", "k": "att_proj", "v": "att_proj", "o": "attn_out",
                         "up": "ff_proj", "gate": "ff_proj", "down": "ff_out"}.get(part, part)
                ck = f"model.transformer.blocks.{i}.{MOLMO_FUSED.get(fused, rest)}"
            elif self.qwen and k == "model.norm.weight":
                ck = "model.transformer.ln_f.weight"
            else:
                ck = k
            out.setdefault(ck, []).append(k)
        return out


def shape(m, name):
    from safetensors import safe_open
    with safe_open(m.r.snap / m.r.index[name], "pt") as f:
        return tuple(f.get_slice(name).get_shape())


def permuted(block, seed):
    g = torch.Generator().manual_seed(seed)
    return {k: v.flatten()[torch.randperm(v.numel(), generator=g)].view_as(v) for k, v in block.items()}


def random_init(block, seed, std):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, v in block.items():
        if v.ndim == 1:      # RMSNorm weights: standard init is ones
            out[k] = torch.ones_like(v, dtype=torch.float32)
        else:
            out[k] = torch.randn(v.shape, generator=g, dtype=torch.float32) * std
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    wd = cfg["weight_diff"]
    out = results_dir(cfg)
    torch.set_num_threads(32)
    models = {n: Model(n, s) for n, s in cfg["models"].items()}

    comps = []  # (label, kind, a, b, fn_b) ; fn_b(i) -> block for b
    for a, b in wd["pairs"]:
        comps.append((f"{a}|{b}", "self" if a == b else "pair", a, b, None))
    pr = wd["references"]["permuted"]
    ri = wd["references"]["random_init"]
    comps.append((f"{pr['model']}|permuted", "reference_permuted", pr["model"], None, "perm"))
    comps.append((f"{ri['model']}|random_init", "reference_random_init", ri["model"], None, "rand"))
    swap_pairs = []
    if wd.get("swapped_order_control"):
        for a, b in wd["pairs"]:
            if models[a].qwen and not models[b].qwen:
                swap_pairs.append((a, b))
                comps.append((f"{a}[ff_swapped]|{b}", "control_swapped_ff", a, b, "swap"))

    rows, per_layer = [], {c[0]: [] for c in comps}
    for i in range(N_LAYERS):
        cache = {}

        def blk(n, swap=False):
            key = (n, swap)
            if key not in cache:
                cache[key] = models[n].block(i, swap_ff=swap)
            return cache[key]

        for label, kind, a, b, mode in comps:
            if mode is None:
                A, B = blk(a), blk(b)
            elif mode == "perm":
                A = blk(a)
                B = permuted(A, pr["seed"] * 1000 + i)
            elif mode == "rand":
                A = blk(a)
                B = random_init(A, ri["seed"] * 1000 + i, ri["std"])
            else:  # swapped ff_proj order on the Qwen side (A)
                A, B = blk(a, swap=True), blk(b)
            val, per = rel_change(A, B)
            per_layer[label].append(val)
            rows.append([label, kind, i, "block", f"{val:.8g}", "", ""])
            for t, (r, na, nd) in per.items():
                rows.append([label, kind, i, t, f"{r:.8g}", f"{na:.8g}", f"{nd:.8g}"])
        print(f"layer {i:2d} " + " ".join(f"{c[0].split('|')[0][:8]}>{per_layer[c[0]][-1]:.3f}" for c in comps[:4]), flush=True)

    for a, b in wd["pairs"]:   # ln_f rows (not in headline)
        val, per = rel_change(models[a].ln_f(), models[b].ln_f())
        rows.append([f"{a}|{b}", "self" if a == b else "pair", "ln_f", "ln_f", f"{val:.8g}",
                     f"{per['ln_f'][1]:.8g}", f"{per['ln_f'][2]:.8g}"])

    with open(out / "weight_diff.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "kind", "layer", "tensor", "rel_change", "norm_a", "norm_diff"])
        w.writerows(rows)

    perm_med = statistics.median(per_layer[f"{pr['model']}|permuted"])
    rule = wd["lineage_rule"]["unsupported_if_ratio_to_permuted_ge"]
    ladder = {tuple(p) for p in wd["ladder_pairs"]}
    lin = []
    for label, kind, a, b, mode in comps:
        med = statistics.median(per_layer[label])
        ratio = med / perm_med
        is_pair = kind == "pair"
        lin.append([label, kind, f"{med:.6g}", f"{min(per_layer[label]):.6g}", f"{max(per_layer[label]):.6g}",
                    f"{perm_med:.6g}", f"{ratio:.4f}",
                    ("unsupported" if ratio >= rule else "supported") if is_pair else "",
                    (a, b) in ladder if is_pair else ""])
    with open(out / "lineage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "kind", "median_over_layers", "min", "max", "permuted_median",
                    "ratio_to_permuted", "lineage", "ladder_pair"])
        w.writerows(lin)

    un = []
    for a, b in wd["pairs"]:
        if a == b:
            continue
        ka, kb = models[a].canonical_keys(), models[b].canonical_keys()
        for k in sorted(set(ka) - set(kb)):
            un.append([f"{a}|{b}", a, k, ";".join(ka[k]), "only_in_a"])
        for k in sorted(set(kb) - set(ka)):
            un.append([f"{a}|{b}", b, k, ";".join(kb[k]), "only_in_b"])
        for k in sorted(set(ka) & set(kb)):
            if len(ka[k]) == 1 and len(kb[k]) == 1:
                s1, s2 = shape(models[a], ka[k][0]), shape(models[b], kb[k][0])
                if s1 != s2:
                    un.append([f"{a}|{b}", "both", k, f"{s1} vs {s2}", "shape_mismatch"])
    with open(out / "unmatched_params.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "model", "canonical_key", "original_keys_or_shapes", "status"])
        w.writerows(un)

    append_run_meta(cfg, "step5_weight_diff", {"permuted_median": perm_med, "lineage_rule_ratio": rule})
    print("comparison, median, ratio_to_permuted, lineage")
    for r in lin:
        print(f"  {r[0]:38s} {r[2]:>10s} {r[6]:>8s} {r[7]}")


if __name__ == "__main__":
    main()
