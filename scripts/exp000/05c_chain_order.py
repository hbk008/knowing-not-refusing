"""EXP-000 follow-up (skeptic, approved 2026-11-14): is the ladder order consistent with distances?

All 10 pairs among the 5 models, per decoder layer, relative change (block and matrix-only),
plus cosine between consecutive updates (W_{k+1}-W_k vs W_{k+2}-W_{k+1}), matrices only.
Criterion fixed before running: with chain order M0..M4 (config order), for every i<j<k
d(i,k) >= d(i,j) and d(i,k) >= d(j,k), d = median over layers (matrix-only); also per layer.
"""
import argparse
import csv
import importlib.util
import itertools
import statistics

import torch

from knr.ladder import REPO, append_run_meta, load_config, rel_change, results_dir

MATRICES = ["att_proj", "attn_out", "ff_proj", "ff_out"]
spec_ = importlib.util.spec_from_file_location("wd05", REPO / "scripts/exp000/05_weight_diff.py")
wd05 = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(wd05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    d = results_dir(cfg)
    torch.set_num_threads(32)
    names = list(cfg["models"])
    models = {n: wd05.Model(n, s) for n, s in cfg["models"].items()}
    pairs = list(itertools.combinations(range(len(names)), 2))
    dist = {(i, j): {"block": [], "matrix": []} for i, j in pairs}
    cos_rows = []
    for layer in range(wd05.N_LAYERS):
        blk = {n: {k: v.to(torch.float64) for k, v in models[n].block(layer).items()} for n in names}
        for i, j in pairs:
            a, b = blk[names[i]], blk[names[j]]
            dist[(i, j)]["block"].append(rel_change(a, b)[0])
            dist[(i, j)]["matrix"].append(rel_change({k: a[k] for k in MATRICES}, {k: b[k] for k in MATRICES})[0])
        for k in range(len(names) - 2):
            u = torch.cat([(blk[names[k + 1]][m] - blk[names[k]][m]).flatten() for m in MATRICES])
            v = torch.cat([(blk[names[k + 2]][m] - blk[names[k + 1]][m]).flatten() for m in MATRICES])
            cos_rows.append([layer, f"{names[k]}->{names[k+1]}", f"{names[k+1]}->{names[k+2]}",
                             f"{float(u @ v / (u.norm() * v.norm())):.6g}"])
        del blk
        print(f"layer {layer:2d} done", flush=True)

    with open(d / "chain_distances.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model_a", "model_b", "chain_gap", "metric", "layer", "rel_change"])
        for (i, j), m in dist.items():
            for metric, vals in m.items():
                for layer, val in enumerate(vals):
                    w.writerow([names[i], names[j], j - i, metric, layer, f"{val:.8g}"])
    with open(d / "chain_update_cosine.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["layer", "update_1", "update_2", "cosine"])
        w.writerows(cos_rows)

    med = {p: statistics.median(m["matrix"]) for p, m in dist.items()}
    trip, viol_med, viol_layer = [], 0, 0
    for i, j, k in itertools.combinations(range(len(names)), 3):
        ok = med[(i, k)] >= med[(i, j)] and med[(i, k)] >= med[(j, k)]
        nl = sum(1 for L in range(wd05.N_LAYERS)
                 if not (dist[(i, k)]["matrix"][L] >= dist[(i, j)]["matrix"][L]
                         and dist[(i, k)]["matrix"][L] >= dist[(j, k)]["matrix"][L]))
        viol_med += (not ok)
        viol_layer += nl
        trip.append([names[i], names[j], names[k], f"{med[(i, j)]:.5g}", f"{med[(j, k)]:.5g}", f"{med[(i, k)]:.5g}",
                     "yes" if ok else "NO", nl])
    with open(d / "chain_order.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["i", "j", "k", "median_d_ij", "median_d_jk", "median_d_ik", "order_consistent_median",
                    "layers_violating_of_36"])
        w.writerows(trip)
    append_run_meta(cfg, "followup_chain_order", {"triplets": len(trip), "median_violations": viol_med,
                                                  "layer_violations_total": viol_layer})
    print(f"triplets={len(trip)} median-level violations={viol_med} layer-level violations={viol_layer}/{36*len(trip)}")
    for t in trip:
        print("  " + " ".join(map(str, t)))


if __name__ == "__main__":
    main()
