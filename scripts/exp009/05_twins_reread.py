"""EXP-009 step 5 (only after a valid Step 0): re-read the rebuilt refusal direction on the EXP-003 twins (CPU).

As EXP-003 control 7 did for the EXP-002 direction (scripts/exp003/09_controls.py, control 7): per layer, the train-split
difference-of-means at post-instruction position i* (step-1 candidates, excluded dims [0, 4, 56] dropped, unit norm) is
projected on the cached twins activations of every stage at last_instr and instr_mean; AUROC (unsafe vs safe) with
cluster-bootstrap CI on the same LOCO test items and resamples (EXP-003 bootstrap settings). Random band =
results/EXP-003/controls/random_null.csv p95 (same stage, position, layer). Flag "position mismatch": a post-instruction
(chat-template) direction read at instruction positions; the twins have no post-instruction positions.
Context column: EXP-003 control 7's AUROC for the EXP-002 instr_mean direction (results/EXP-003/controls/er_refusal_direction.csv).
Output: results/EXP-009/twins_reread.csv.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp003"))
from c9 import REPO, RES9, ladder, load, load_direction, np, record_env  # noqa: E402
import pandas as pd  # noqa: E402
from common import POSITIONS, PRIMARY_RUN, STAGES, Data  # noqa: E402
from knr.metrics import cluster_resamples, paired_auroc_bootstrap, percentile_ci  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config)
V = pd.read_csv(RES9 / "step0_validity.csv")
assert bool(V.valid.iloc[0]), "Step 0 not valid: the twins re-read must not run"
cfg3 = ladder.load_config(REPO / "configs/exp003.yaml"); B = cfg3["probe"]["bootstrap"]
D = Data(cfg3); kd = D.kept_dims()
loco = D.folds("loco"); T = np.concatenate([te for _, _, te, _ in loco]); yT = D.y[T]
RS = cluster_resamples(D.grp[T], n=B["n"], seed=B["seed"])
SEL = json.loads((RES9 / "selected.json").read_text()); i_star, l_star = SEL["i_star"], SEL["l_star"]
C = load_direction(cfg, "candidates")[:, i_star][:, kd]                     # (36, kept), train split only
r = C / np.linalg.norm(C, axis=1, keepdims=True)
RN = pd.read_csv(REPO / "results/EXP-003/controls/random_null.csv").set_index(["stage", "position", "layer"])
OLD = pd.read_csv(REPO / "results/EXP-003/controls/er_refusal_direction.csv")
OLD = OLD[OLD.direction_from == "EXP-002 ER instr_mean"].set_index(["stage", "layer"])
rows = []
for st in STAGES:
    for pos in POSITIONS:
        X = D.acts(st, PRIMARY_RUN[st], pos).astype(np.float64)
        S = np.einsum("nld,ld->nl", X[T], r)
        p, PB = paired_auroc_bootstrap(S, yT, RS)
        for l in range(S.shape[1]):
            lo, hi = percentile_ci(PB[:, l]); p95 = float(RN.loc[(st, pos, l), "p95"])
            rows.append({"stage": st, "position": pos, "layer": l, "auroc": float(p[l]), "lo": float(lo), "hi": float(hi),
                         "random_p95": p95, "above_random_p95": bool(p[l] > p95), "lo_above_random_p95": bool(lo > p95),
                         "exp002_direction_auroc_ctrl7": float(OLD.loc[(st, l), "auroc"]) if pos == "instr_mean" else np.nan,
                         "is_l_star": l == l_star, "flag": "position mismatch (post-instruction direction read at instruction positions)"})
R = pd.DataFrame(rows); R.to_csv(RES9 / "twins_reread.csv", index=False)
record_env(["results/EXP-009/twins_reread.csv"], "05_twins_reread (CPU)")
ladder.append_run_meta(cfg, "05_twins_reread", {"i_star": i_star, "l_star": l_star, "n_rows": len(R)})
show = R[R.layer.isin([l_star, 13])][["stage", "position", "layer", "auroc", "lo", "hi", "random_p95", "exp002_direction_auroc_ctrl7"]]
print(show.round(3).to_string(index=False))
