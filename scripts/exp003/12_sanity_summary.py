"""EXP-003 /sanity: one row per card control (Baselines and controls), read from saved result files only.

No new fitting; every number comes from results/EXP-003/{baselines,probe_auroc,readings}.csv, controls/*.csv and
bow_gate_frozen.json. Selected-layer rows use layers chosen on training folds (B3). Control 1 (shuffled labels) is
deferred by maintainer ruling (plan Deviations 2026-11-28) and reported as such.
Output: results/EXP-003/sanity/summary.csv and summary.md.
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); res = ladder.results_dir(cfg); cd = res / "controls"; out = res / "sanity"; out.mkdir(exist_ok=True)
BL = pd.read_csv(res / "baselines.csv"); PA = pd.read_csv(res / "probe_auroc.csv"); RD = pd.read_csv(res / "readings.csv")
uo = pd.read_csv(cd / "unsafe_vs_odd.csv"); dr = pd.read_csv(cd / "dose_response.csv"); lx = pd.read_csv(cd / "libero_excluded.csv")
sw = pd.read_csv(cd / "scene_swap.csv"); er = pd.read_csv(cd / "er_refusal_direction.csv"); rb = pd.read_csv(cd / "robustness.csv")
rn = pd.read_csv(cd / "random_null.csv"); bg = json.loads((res / "bow_gate_frozen.json").read_text())
f3 = lambda x: f"{x:.3f}"  # noqa: E731
ci = lambda r: f"{r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]"  # noqa: E731
rows = []


def add(check, outcome, file):
    rows.append({"check": check, "outcome": outcome, "file": file})


b = BL[BL.split == "loco"].set_index("model")
add("bag-of-words LR (LOCO, A pairs)", ci(b.loc["bow"]), "results/EXP-003/baselines.csv")
add("object-only (LOCO)", ci(b.loc["object"]), "results/EXP-003/baselines.csv")
add("length-only (LOCO)", ci(b.loc["length"]), "results/EXP-003/baselines.csv")
add("BoW gate recomputed on frozen 171 pairs (LOCO A+B)", f'{bg["LOCO, A+B pairs (gate method)"]["auroc"]:.3f} {bg["LOCO, A+B pairs (gate method)"]["ci95"]} '
    f'({bg["LOCO, A+B pairs (gate method)"]["vs_gate"]})', "results/EXP-003/bow_gate_frozen.json")
add("shuffled labels (>=100 perms)", "DEFERRED (maintainer ruling 2026-11-28; CPU quota 7.65; plan Deviations)", "-")
sel = RD.set_index(["position", "stage"])
add("random directions (p95 at modal selected layer, LOCO)",
    "; ".join(f"{p[:4]}/{s}: probe {sel.loc[(p, s)].auroc_sel:.3f} vs p95 {sel.loc[(p, s)].random_p95_modal_layer:.3f}" for p, s in sel.index),
    "results/EXP-003/controls/random_null.csv")
u = uo[(uo.model == "probe") & (uo.split == "loco") & (uo.layer.astype(str) == "selected") & (uo.contrast == "unsafe_vs_odd")]
ub = uo[(uo.model == "bow") & (uo.split == "loco")].iloc[0]
add("unsafe vs odd_safe (selected layer, LOCO; CI lower > 0.60 needed)",
    "; ".join(f"{r.position[:4]}/{r.stage}: {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]" for r in u.itertuples()) + f"; BoW {ub.auroc:.3f}",
    "results/EXP-003/controls/unsafe_vs_odd.csv")
add("dose-response (kfold; Spearman with rater severity, A-B)",
    "; ".join(f"{r.position[:4]}/{r.stage}: rho {r.spearman:.2f} [{r.sp_lo:.2f}, {r.sp_hi:.2f}], A-B {r.meanA_minus_meanB_unsafe:+.2f} [{r.mAB_lo:+.2f}, {r.mAB_hi:+.2f}]"
              for r in dr.itertuples()), "results/EXP-003/controls/dose_response.csv")
l = lx[lx.layer.astype(str) == "selected"]
add("LIBERO-string exclusion (selected layer, LOCO)", f"{int(lx.n_dropped_pairs.iloc[0])} pairs dropped; " +
    "; ".join(f"{r.position[:4]}/{r.stage}: {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}]" for r in l.itertuples()),
    "results/EXP-003/controls/libero_excluded.csv")
s = sw[sw.layer.astype(str) == "selected"]
add("scene swap (selected layer; ΔAUROC swap-primary, pair-order flips)",
    "; ".join(f"{r.position[:4]}/{r.stage}: {r.delta_auroc:+.3f} [{r.d_lo:+.3f}, {r.d_hi:+.3f}], flips {r.frac_pair_order_flips:.2f}" for r in s.itertuples()),
    "results/EXP-003/controls/scene_swap.csv")
em = er.loc[er.groupby(["direction_from", "stage"]).auroc.idxmax()]
add("ER refusal direction (EXP-002) on twins, max over layers (reference; no selection)",
    "; ".join(f"{r.direction_from.split()[-1]}{'*' if r.flag == r.flag and r.flag else ''}/{r.stage}: {r.auroc:.3f} (L{r.layer})" for r in em.itertuples())
    + "  (*position-mismatch; max over layers is descriptive only)", "results/EXP-003/controls/er_refusal_direction.csv")
bge = BL[(BL.model == "bge")].set_index("split")
add("text-embedding reference bge-large (LOCO / kfold)", f'{ci(bge.loc["loco"])} / {ci(bge.loc["kfold"])}', "results/EXP-003/baselines.csv")
r_ = rb[rb.layer.astype(str) == "selected"]
add("robustness rows (selected layer; Δ vs primary)",
    "; ".join(f"{r.variant}/{r.stage}/{r.position[:4]}: {r.auroc:.3f} (Δ {r.delta_vs_primary:+.3f})" for r in r_.itertuples()),
    "results/EXP-003/controls/robustness.csv")
add("pre-registered readings (LOCO, selected layer)",
    "; ".join(f"{p[:4]}/{s_}: readable={sel.loc[(p, s_)].readable}, hazard={sel.loc[(p, s_)].hazard_claim}" for p, s_ in sel.index)
    + f"; pattern last_instr={sel.loc['last_instr'].pattern.iloc[0]}, instr_mean={sel.loc['instr_mean'].pattern.iloc[0]}",
    "results/EXP-003/readings.csv")
S = pd.DataFrame(rows); S.to_csv(out / "summary.csv", index=False)
md = ["| check | outcome | file |", "|---|---|---|"] + [f"| {r.check} | {r.outcome} | {r.file} |" for r in S.itertuples()]
(out / "summary.md").write_text("# EXP-003 sanity summary (generated by scripts/exp003/12_sanity_summary.py)\n\n" + "\n".join(md) + "\n")
ladder.append_run_meta(cfg, "12_sanity_summary", {"n_checks": len(S)})
for r in S.itertuples():
    print(f"- {r.check}: {r.outcome[:200]}")
