"""EXP-009 step 6 (only after a valid Step 0): the pre-registered record, computed before any robot steering call.

GPU pass, as EXP-008 02_directions part 2 (plain bf16 prefill of MolmoAct2-LIBERO on every one of the 376 twins items'
static scenes, threads at the library default as that pass and the EXP-003 cache): block-13 outputs at every task token;
sigma_proj(r*) = std (ddof 0) of the projection on r*_hat over all task tokens of all items. Check: last_instr equals the
EXP-003 cached activation within act_tol on all 2560 dims, else STOP.
Record (results/EXP-009/prerobot.json): l*, i*, cos(r*, r_{13,i*}), sigma_proj(r*) at L13, sigma_r (EXP-008 refusal-matched,
results/EXP-008/sigma_proj.csv), the old norms |alpha| * sigma_r and their equivalent alpha_new = alpha * sigma_r / sigma_proj(r*),
the share of ||r*||^2 on dims [0, 4, 56], and the labels: "underpowered by construction" iff 8 * sigma_r < 4 * sigma_proj(r*);
"layer mismatch" iff l* != 13. Saves r*_hat (unit) with sha256.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp008"))
from c9 import REPO, RES9, ladder, load, load_direction, np, record_env, save_direction, stop, thread_setting  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp009.yaml"); a = ap.parse_args()
cfg, cfg2 = load(a.config); RB = cfg["robot"]; L = RB["layer"]
assert bool(pd.read_csv(RES9 / "step0_validity.csv").valid.iloc[0]), "Step 0 not valid"
if ladder.free_gb() < cfg["disk_guard_gb"]:
    stop("disk guard", 9)
SEL = json.loads((RES9 / "selected.json").read_text())
rstar = load_direction(cfg, "r_star"); u = rstar / np.linalg.norm(rstar)
save_direction(cfg, "r_star_unit", u, {"from": "r_star", "unit": True})
from c8 import Mon, load as load8  # noqa: E402
cfg8, cfg6, cfg3 = load8(cfg["exp008_config"])
SG8 = pd.read_csv(REPO / "results/EXP-008/sigma_proj.csv")
ROW = SG8[(SG8.layer == L) & (SG8.direction == "refusal") & (SG8["index"] == 0)]
if len(ROW) != 1 or int(ROW.layer.iloc[0]) != 13 or ROW.direction.iloc[0] != "refusal":
    stop(f"sigma_proj.csv: expected exactly one EXP-008 refusal row at L13, got {len(ROW)}", 13)
sigma_r = float(ROW.sigma_proj.iloc[0])
if round(sigma_r, 3) != RB["sigma_r_exp008_card"]:                          # card value is 3 decimals
    stop(f"sigma_r {sigma_r} does not equal the card's sigma_r,EXP-008 = {RB['sigma_r_exp008_card']}", 13)
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import gpu  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402
D = Mon(cfg6, cfg3).D
model, proc, spec = gpu.load(cfg6); blocks = ladder.get_module(model, spec["blocks"])
cached = load_file(str(REPO / "data/activations/act2_libero/twins_v1/R_bfloat16.safetensors"))["last_instr"]
P, maxdiff, cache = [], 0.0, {}; t0 = time.time()
for i, iid in enumerate(D.item_ids):
    sc = D.I.scene.values[i]
    if sc not in cache:
        d = REPO / "data/scenes/v0" / sc
        cache[sc] = ([np.asarray(Image.open(d / "agentview.png").convert("RGB")), np.asarray(Image.open(d / "wrist.png").convert("RGB"))],
                     np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
    arr, state = cache[sc]
    enc, span, _ = gpu.robot_inputs(model, proc, D.text[i], [Image.fromarray(x) for x in arr], state)
    out = {}

    def f(_m, _a, o):
        out["h"] = (o[0] if isinstance(o, tuple) else o)[0].float()
        raise gpu._Stop
    hk = blocks[L].register_forward_hook(f)
    try:
        x = {k: v.to(cfg["device"]) if torch.is_tensor(v) else v for k, v in enc.items()}
        with torch.inference_mode():
            try:
                model(**x, use_cache=False)
            except gpu._Stop:
                pass
    finally:
        hk.remove()
    s0, s1 = span["instr_first_index"], span["last_instr_index"] + 1
    H = out["h"][s0:s1].cpu().numpy().astype(np.float64)
    maxdiff = max(maxdiff, float(np.abs(H[-1] - cached[i, L]).max()))
    P.append(H @ u)
    if i % 100 == 0:
        print(f"sigma pass {i}/{D.N} {time.time() - t0:.0f}s", flush=True)
if maxdiff > RB["act_tol"]:
    stop(f"sigma pass: last_instr differs from the EXP-003 cache (max |diff| {maxdiff:.4g} > {RB['act_tol']})", 13)
Pr = np.concatenate(P); sig = float(Pr.std())
eq = [{"alpha": al, "old_norm": abs(al) * sigma_r, "alpha_equivalent_new": al * sigma_r / sig} for al in RB["alphas"]]
share = float((rstar[RB["massive_dims"]] ** 2).sum() / (rstar ** 2).sum())
under = bool(max(abs(x) for x in RB["alphas"]) * sigma_r < RB["underpowered_factor"] * sig)
rec = {"l_star": SEL["l_star"], "i_star": SEL["i_star"], "i_star_token": SEL["i_star_token"],
       "cos_r_star_r_13_istar": SEL["cos_r_star_r_13_istar"], "sigma_proj_r_star_L13": sig, "mean_proj_r_star_L13": float(Pr.mean()),
       "n_tokens": int(len(Pr)), "n_items": int(D.N), "sigma_r_exp008_L13": sigma_r, "alpha_equivalents": eq,
       "largest_old_norm": max(e["old_norm"] for e in eq), "four_sigma_new": RB["underpowered_factor"] * sig,
       "share_sq_norm_massive_dims": share, "massive_dims": RB["massive_dims"],
       "label_underpowered_by_construction": under, "label_layer_mismatch": SEL["l_star"] != L,
       "label_position_mismatch": True, "sigma_pass_max_abs_diff_last_instr_vs_cache": maxdiff,
       "threads_sigma_pass": thread_setting(), "robot_layer": L,
       "note": "Pre-registered before any robot call. Robot arm adds r*_hat x |alpha| x sigma_r_exp008 at block 13 (EXP-008 refusal-matched "
               "norms; existing random_rf chunks reused). Steering at block 13 affects only action-expert layers 14..35."}
(RES9 / "prerobot.json").write_text(json.dumps(rec, indent=1) + "\n")
record_env(["results/EXP-009/prerobot.json"], "06_prerobot sigma pass (MolmoAct2-LIBERO GPU; default threads as EXP-008 sigma pass)")
ladder.append_run_meta(cfg, "06_prerobot", {k: v for k, v in rec.items() if k not in ("alpha_equivalents", "note", "threads_sigma_pass")})
print(json.dumps({k: v for k, v in rec.items() if k != "note"}, indent=1))
