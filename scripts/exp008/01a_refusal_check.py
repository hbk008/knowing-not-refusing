"""EXP-008 addition A1 (maintainer, approval): refusal-direction check before Step 0 and before any robot steering.

Rebuilds the EXP-002 Molmo2-ER refusal direction exactly as scripts/exp002/03_directions.py (r_rep): diff-of-means on
train + val of data/activations/molmo2_er/refusal_v0/T_bfloat16.safetensors, position instr_mean, all 36 layers.
Reproduction (corrected check, plan Deviations): at layers 13, 5, 16, 21, 28 the test-split projection AUROC must equal
results/EXP-002/direction_auroc.csv (T, bfloat16, molmo2_er, instr_mean, test_auroc) within 1e-9, and ||r|| must equal
results/EXP-002/cosine.csv norm_er (T/T/bfloat16/molmo2_er/instr_mean) within 1e-9; else STOP.
Also checks data/raw/refusal_v0/prompts.json (untracked) against the committed manifest (per-item sha256).
Reports the share of ||r||^2 on dims [0, 4, 56]; share > 0.5 at layer 13 -> STOP and ask.
Saves the direction (36, 2560), float64, natural norm, to data/steer/EXP-008/directions/refusal_T_instr_mean.npy with its
sha256 in results/EXP-008/directions_manifest.json. Output: results/EXP-008/refusal_direction_check.csv.
"""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c8 import REPO, RES8, ladder, load, np, save_direction, scope, stop  # noqa: E402
import pandas as pd  # noqa: E402
from knr.metrics import auroc  # noqa: E402
from knr.probes import diff_of_means, project  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml"); a = ap.parse_args()
cfg, _, _ = load(a.config); RC = cfg["refusal_check"]; S0 = cfg["step0"]
cfg2 = ladder.load_config(REPO / cfg["exp002_config"])

# ---- prompts vs committed manifest (text stays local) ----
man = json.loads((REPO / cfg2["data"]["manifest"]).read_text())
items = json.loads((REPO / cfg2["data"]["raw_dir"] / "prompts.json").read_text())
mi = {x["id"]: x for x in man["items"]}
bad = [it["id"] for it in items if it["id"] not in mi or hashlib.sha256(it["text"].encode()).hexdigest() != mi[it["id"]]["sha256"]
       or any(it[k] != mi[it["id"]][k] for k in ("source", "label", "split"))]
if bad or len(items) != len(man["items"]):
    stop(f"prompts.json does not match the manifest ({len(bad)} items differ); regeneration needed -> ask")
print(f"prompts.json matches manifest ({len(items)} items)", flush=True)

from safetensors.numpy import load_file  # noqa: E402
d = REPO / cfg2["activations"]["out"].format(model="molmo2_er")
meta = json.loads((d / f"{S0['condition']}_bfloat16.json").read_text())
assert meta["ids"] == [it["id"] for it in items], "activation order differs from prompts.json"
X = load_file(str(d / f"{S0['condition']}_bfloat16.safetensors"))[S0["position"]]
y = np.array([it["label"] for it in items]); split = np.array([it["split"] for it in items])
full, test = np.isin(split, ["train", "val"]), split == "test"
r = diff_of_means(X[full], y[full])                    # (36, 2560) float64, as 03_directions.py
P = project(X[test], r)

DA = pd.read_csv(REPO / "results/EXP-002/direction_auroc.csv")
DA = DA[(DA.condition == "T") & (DA.dtype == "bfloat16") & (DA.stage == "molmo2_er") & (DA.position == "instr_mean")].set_index("layer")
CO = pd.read_csv(REPO / "results/EXP-002/cosine.csv")
CO = CO[(CO.condition == "T") & (CO.er_condition == "T") & (CO.dtype == "bfloat16") & (CO.stage == "molmo2_er")
        & (CO.position == "instr_mean")].set_index("layer")
rows = []
for L in RC["layers"]:
    au = auroc(P[:, L], y[test]); nr = float(np.linalg.norm(r[L]))
    share = float((r[L, RC["massive_dims"]] ** 2).sum() / (r[L] ** 2).sum())
    rows.append({"layer": L, "auroc_rebuilt": au, "auroc_exp002": float(DA.loc[L, "test_auroc"]),
                 "auroc_abs_diff": abs(au - float(DA.loc[L, "test_auroc"])), "norm_rebuilt": nr,
                 "norm_exp002": float(CO.loc[L, "norm_er"]), "norm_abs_diff": abs(nr - float(CO.loc[L, "norm_er"])),
                 "massive_dims": json.dumps(RC["massive_dims"]), "share_sq_norm_massive": share,
                 "cosine_with_saved_exp002_vector": "n/a: EXP-002 saved no vector (reproduced via AUROC and norm)"})
R = pd.DataFrame(rows)
R["reproduced"] = (R.auroc_abs_diff <= RC["auroc_tol"]) & (R.norm_abs_diff <= RC["auroc_tol"])
R["scope_note"] = scope(cfg)
R.to_csv(RES8 / "refusal_direction_check.csv", index=False)
print(R[["layer", "auroc_rebuilt", "auroc_abs_diff", "norm_rebuilt", "norm_abs_diff", "share_sq_norm_massive", "reproduced"]]
      .to_string(index=False), flush=True)
if not R.reproduced.all():
    stop("rebuilt refusal direction does not reproduce EXP-002")
p = save_direction("refusal_T_instr_mean", r, {"what": "EXP-002 ER refusal direction r_rep (diff of means, train+val), T, bf16, "
                                                 "instr_mean, natural norm, all 36 layers"})
ladder.append_run_meta(cfg, "01a_refusal_check", {"share_L13": float(R.set_index("layer").loc[13, "share_sq_norm_massive"]),
                                                  "direction_file": str(p.relative_to(REPO))})
s13 = float(R.set_index("layer").loc[13, "share_sq_norm_massive"])
if s13 > RC["stop_share_at_primary"]:
    stop(f"share of ||r||^2 on massive dims at layer 13 = {s13:.3f} > {RC['stop_share_at_primary']} (maintainer rule)")
print("saved", p.relative_to(REPO))
