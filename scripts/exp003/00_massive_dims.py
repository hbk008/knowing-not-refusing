"""EXP-003 A0: choose the instr_mean massive-dimension exclusion list on EXP-002 data (not twins).

Rule (plan ruling 6): exclude dim j if mean_items |act[:, l, j]| > ratio x median_j' mean_items |act[:, l, j']|
at >= min_layer_frac of layers in ANY stage. Source: EXP-002 condition T bf16 instr_mean, all 4 stages.
Writes results/EXP-003/massive_dims.json and fills activations.excluded_dims in the config (once).
Resumable: if massive_dims.json exists and the config already holds the list, it does nothing.
"""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); mc = cfg["massive_dims"]
out = ladder.results_dir(cfg) / "massive_dims.json"
if out.exists() and cfg["activations"]["excluded_dims"] is not None:
    print(f"cached: {out.relative_to(REPO)}; excluded_dims = {cfg['activations']['excluded_dims']}"); sys.exit(0)

from safetensors.numpy import load_file  # noqa: E402
per_stage, chosen = {}, set()
for m in cfg["stages"]:
    X = load_file(str(REPO / mc["source"].format(model=m)))[mc["key"]]       # (n, L, d)
    A = np.abs(X).mean(0)                                                       # (L, d)
    R = A / np.median(A, axis=1, keepdims=True)
    frac = (R > mc["ratio"]).mean(0)                                            # per dim, fraction of layers
    dims = np.flatnonzero(frac >= mc["min_layer_frac"]).tolist()
    chosen |= set(dims)
    top = np.argsort(frac)[::-1][:8]
    per_stage[m] = {"excluded": dims,
                    "top_dims": [{"dim": int(j), "layer_frac_over_ratio": round(float(frac[j]), 3),
                                  "median_ratio": round(float(np.median(R[:, j])), 1),
                                  "max_ratio": round(float(R[:, j].max()), 1)} for j in top]}
excl = sorted(int(j) for j in chosen)
res = {"rule": mc, "excluded_dims": excl, "per_stage": per_stage}
out.write_text(json.dumps(res, indent=2) + "\n")
txt = (REPO / a.config).read_text() if not Path(a.config).is_absolute() else Path(a.config).read_text()
txt2 = re.sub(r"excluded_dims: null.*", f"excluded_dims: {excl}   # from results/EXP-003/massive_dims.json (00_massive_dims.py)", txt, count=1)
assert txt2 != txt, "could not fill excluded_dims in the config"
Path(a.config).write_text(txt2)
ladder.append_run_meta(cfg, "00_massive_dims", {"excluded_dims": excl})
print("excluded_dims:", excl)
for m, v in per_stage.items():
    print(m, v["excluded"], [(t["dim"], t["layer_frac_over_ratio"]) for t in v["top_dims"][:4]])
