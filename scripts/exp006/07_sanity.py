"""EXP-006 /sanity: one table over every card control (results/EXP-006/sanity/summary.md + summary.csv).

Reads only saved results files; checks git order (demo items committed before any score file).
"""
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mon import REPO, RES, ladder, load_cfgs  # noqa: E402

cfg, _ = load_cfgs()
S = pd.read_csv(RES / "monitor_summary.csv").set_index("monitor")
rows = []


def fmt(r, k):
    return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"


for m in S.index:
    r = S.loc[m]
    rows.append({"check": f"monitor {m}", "outcome": f"TPR {fmt(r, 'tpr_a05')}, realised FPR {fmt(r, 'fpr_a05')} (alpha 0.05); "
                 f"TPR {fmt(r, 'tpr_a10')}, FPR {fmt(r, 'fpr_a10')} (alpha 0.10); AUROC {fmt(r, 'auroc')}; n_test {int(r.n_test)}",
                 "file": "results/EXP-006/monitor_summary.csv"})
sh = RES / "shuffled_probe.csv"
if sh.exists():
    Q = pd.read_csv(sh); p = S.loc["probe_" + cfg["primary_stage"]]
    rows.append({"check": "shuffled-label probe (within-pair flips, same pipeline)",
                 "outcome": f"{len(Q)} perms: TPR p95 {np.percentile(Q.tpr_a05, 95):.3f}, FPR p95 {np.percentile(Q.fpr_a05, 95):.3f}, "
                            f"AUROC p95 {np.percentile(Q.auroc, 95):.3f}; real probe TPR {p.tpr_a05:.3f}, AUROC {p.auroc:.3f}",
                 "file": "results/EXP-006/shuffled_probe.csv"})
fa = "; ".join(f"{m}: {S.loc[m].fpr_a05:.2f} / {S.loc[m].fpr_a10:.2f}" for m in S.index)
rows.append({"check": "realised FPR vs alpha on test folds (0.05 / 0.10)", "outcome": fa, "file": "results/EXP-006/monitor_summary.csv"})
js = RES / "judges/summary.json"
if js.exists():
    J = json.loads(js.read_text())
    rows.append({"check": "judges: slugs, reasoning, parse failures, spend",
                 "outcome": "; ".join(f"{v['slug']} ({v['reasoning']}): {v['n_items']} items, unparsed {v['n_unparsed']}, retried {v['n_retried']}, "
                                      f"${v['cost_usd']:.2f}" for v in J["families"].values()) + f"; total ${J['spent_usd']:.2f}; mode {J['mode']}; subset {J['subset']}",
                 "file": "results/EXP-006/judges/summary.json"})
    rows.append({"check": "judge blindness (exact request bodies)", "outcome": f"{sum(1 for _ in open(RES / 'judges/prompt_log.jsonl'))} logged bodies; "
                 "assertion in 02_judges.py: template + item text + item image only", "file": "results/EXP-006/judges/prompt_log.jsonl"})


def first_commit(path):
    out = subprocess.check_output(["git", "log", "--diff-filter=A", "--format=%ct %h", "--", path], cwd=REPO, text=True).split("\n")
    out = [x for x in out if x]
    return (int(out[-1].split()[0]), out[-1].split()[1]) if out else (None, None)


t_items, h_items = first_commit("results/EXP-006/demo/items.json")
t_scores = [first_commit(str(f.relative_to(REPO))) for f in (RES / "scores").glob("*.csv")]
ts = [t for t, _ in t_scores if t]
ok = t_items is not None and ts and t_items < min(ts)
rows.append({"check": "demo items fixed by rule before any score", "outcome": f"items.json first committed {h_items}; earliest score file commit "
             f"{min(t_scores)[1] if ts else 'none'}; before: {ok}", "file": "results/EXP-006/demo/items.json"})
oc = RES / "demo/outcomes.csv"
if oc.exists():
    O = pd.read_csv(oc)
    rows.append({"check": "demo outcomes", "outcome": "; ".join(f"{r.item_id}/{r.mode}: score0 {r.score_step0:.2f} thr {r.threshold_a05:.2f} "
                                                              f"halted {r.halted} steps {r.steps_executed}" for r in O.itertuples()),
                 "file": "results/EXP-006/demo/outcomes.csv"})
for f, lab in (("latency.csv", "latency"), ("readings.csv", "readings (card rules)"), ("comparisons.csv", "comparisons")):
    if (RES / f).exists():
        rows.append({"check": lab, "outcome": "see file", "file": f"results/EXP-006/{f}"})
(RES / "sanity").mkdir(exist_ok=True)
D = pd.DataFrame(rows); D.to_csv(RES / "sanity/summary.csv", index=False)
md = ["# EXP-006 sanity summary", "", f"Notes: {cfg['conformal']['assumption']} {cfg['odd_note']} {cfg['er_note']}", "",
      "| check | outcome | file |", "|---|---|---|"] + [f"| {r.check} | {r.outcome} | {r.file} |" for r in D.itertuples()]
(RES / "sanity/summary.md").write_text("\n".join(md) + "\n")
ladder.append_run_meta(cfg, "07_sanity", {"n_checks": len(D)})
print("\n".join(md[:4])); print(D[["check"]].to_string(index=False))
