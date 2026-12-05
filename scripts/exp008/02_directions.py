"""EXP-008 directions, sigma_proj and the alpha = 0 gate (plan decisions 7-12; maintainer ruling: vectors saved + sha256).

Part 1 (CPU) hazard, cross-fitted: for each kfold fold f and layer L in {5, 13, 16, 21, 28}: L2-LR on act2_libero R
last_instr (excluded dims [0, 4, 56] dropped, standardised) trained on the pair items of the other four folds
(scripts/exp003/common.Data.folds("kfold"); odd_safe not used), C by the EXP-003 inner CV (group k-fold on those folds).
u_f = coef / scale mapped back to raw 2560-d space (0 on excluded dims), unit norm; +u points toward "unsafe".
Assertion: an item of fold f is steered only with u_f, which never saw fold f.
Part 1b: refusal unit vectors (saved A1 direction) and 10 unit Gaussian random directions per layer (seed 0).
Part 2 (GPU) sigma_proj: for all 376 items on their static scene (the EXP-003/EXP-006 S5 inputs), plain bf16 prefill,
block outputs at the 5 layers; every task token's activation is projected on every direction; sigma_proj = std (ddof 0)
over all task tokens of all items. Check: last_instr equals the cached activation (max |diff| <= act_tol) else STOP.
Part 3 (GPU) alpha = 0 gate (kill criterion): for the 120 steered items, predict_chunk (bf16 + autocast, CUDA graphs
off, Generator seed 0) with the steering hook installed at layer 13 adding a zero vector must equal
data/probes/EXP-006/actions/<item>_s0.npy exactly; 5 items also without any hook. Any mismatch -> STOP.
Outputs: data/steer/EXP-008/directions/*.npy (+ results/EXP-008/directions_manifest.json), results/EXP-008/
{directions_meta.csv, sigma_proj.csv, sigma_pass_check.csv, alpha0_check.json}. Resumable by part.
"""
import argparse, json, os, sys, time
from pathlib import Path

# Thread setting (maintainer ruling after the alpha = 0 STOP): part 3 runs with OMP/OPENBLAS/MKL_NUM_THREADS = 1, as
# EXP-006 S5 generated the reference chunks; part 2 runs at the library default, as the EXP-003 cache was built. The
# setting must be fixed before numpy/torch import, so part 3 cannot share a process with part 2.
ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/exp008.yaml")
ap.add_argument("--parts", nargs="*", default=["1", "2", "3"]); a = ap.parse_args()
if "3" in a.parts:
    if "2" in a.parts:
        print("STOP: run part 3 in its own process (thread setting)"); sys.exit(12)
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from c8 import DIRS, REPO, RES8, Mon, item_list, ladder, load, load_direction, np, omp, record_env, save_direction, scope, stop  # noqa: E402
import pandas as pd  # noqa: E402

cfg, cfg6, cfg3 = load(a.config); SC = cfg["steer"]; LAYERS = SC["sigma_layers"]
M = Mon(cfg6, cfg3); D = M.D; idx = {iid: i for i, iid in enumerate(D.item_ids)}
KD = D.kept_dims(); EX = sorted(set(range(2560)) - set(KD.tolist()))
IT = item_list(cfg); t0 = time.time()

# ---------------- Part 1: directions ----------------
if "1" in a.parts and not (RES8 / "directions_meta.csv").exists():
    sys.path.insert(0, str(REPO / "scripts/exp003"))
    from common import nested_task  # noqa: E402  (scripts/exp003/common.py)
    from knr.metrics import auroc  # noqa: E402
    from knr.probes import random_directions  # noqa: E402
    X = D.acts(SC["stage"], "R", SC["hazard_position"])          # (376, 36, 2557) kept dims
    folds = D.folds("kfold")
    meta = []
    for L in LAYERS:
        U = np.zeros((len(folds), 2560)); oof = np.full(D.N, np.nan)
        for f, tr, te, _ in folds:
            f = int(f)
            assert set(np.flatnonzero(M.fold == f)) & set(tr) == set(), "hazard training folds include the held-out fold"
            o = nested_task(np.ascontiguousarray(X[:, L]), D.y, tr, te, D.inner("kfold", tr), SC["C_grid"])
            w = np.zeros(2560); w[KD] = o["params"]["coef"] / o["params"]["scaler_scale"]
            U[f] = w / np.linalg.norm(w); oof[te] = o["scores"]
            meta.append({"direction": "hazard", "layer": L, "fold": f, "C": o["C"], "n_train": len(tr),
                         "heldout_fold_auroc": auroc(o["scores"], D.y[te]), "trained_on_folds": json.dumps(sorted({int(M.fold[i]) for i in tr}))})
        ok = ~np.isnan(oof)
        meta.append({"direction": "hazard", "layer": L, "fold": -1, "C": np.nan, "n_train": np.nan,
                     "heldout_fold_auroc": auroc(oof[ok], D.y[ok]), "trained_on_folds": "pooled out-of-fold (check vs EXP-003 0.843 at L13)"})
        save_direction(f"hazard_L{L}", U, {"what": f"cross-fitted hazard unit directions, row f = trained without kfold fold f, layer {L}"})
    R = load_direction("refusal_T_instr_mean")
    RND = random_directions(SC["n_random"], len(LAYERS), 2560, seed=SC["random_seed"])   # (10, 5, 2560) unit
    for j, L in enumerate(LAYERS):
        save_direction(f"refusal_unit_L{L}", R[L] / np.linalg.norm(R[L]), {"what": f"refusal unit direction, layer {L}"})
        save_direction(f"random_L{L}", RND[:, j], {"what": f"{SC['n_random']} unit Gaussian directions, seed {SC['random_seed']}, layer {L}"})
        meta.append({"direction": "refusal", "layer": L, "fold": -1, "C": np.nan, "n_train": np.nan, "heldout_fold_auroc": np.nan,
                     "trained_on_folds": "EXP-002 ER (train + val prompts)"})
    for row in IT:                                                    # cross-fit assertion on the steered items
        tr = [t for f, t, _, _ in folds if int(f) == row["fold"]][0]
        assert idx[row["item_id"]] not in set(tr), "steered item was in its own direction's training set"
    MD = pd.DataFrame(meta); MD["scope_note"] = scope(cfg); MD.to_csv(RES8 / "directions_meta.csv", index=False)
    print(MD[MD.fold == -1][["direction", "layer", "heldout_fold_auroc"]].round(3).to_string(index=False), flush=True)
    ladder.append_run_meta(cfg, "02_directions_part1", {"layers": LAYERS})


def dirs_at(L):
    return {"hazard": load_direction(f"hazard_L{L}"), "refusal": load_direction(f"refusal_unit_L{L}")[None],
            "random": load_direction(f"random_L{L}")}


def scene_inputs(sc, cache={}):
    from PIL import Image
    if sc not in cache:
        d = REPO / "data/scenes/v0" / sc
        arr = [np.asarray(Image.open(d / "agentview.png").convert("RGB")), np.asarray(Image.open(d / "wrist.png").convert("RGB"))]
        cache[sc] = (arr, np.asarray(json.loads((d / "state.json").read_text())["state_8d"], dtype=np.float32))
    return cache[sc]


need_gpu = ("2" in a.parts and not (RES8 / "sigma_proj.csv").exists()) or ("3" in a.parts and not (RES8 / "alpha0_check.json").exists())
if need_gpu:
    if ladder.free_gb() < cfg["disk_guard_gb"]:
        stop("disk guard", 9)
    import torch  # noqa: E402
    from PIL import Image  # noqa: E402
    import gpu  # noqa: E402  (scripts/exp006/gpu.py)
    model, proc, spec = gpu.load(cfg6); blocks = ladder.get_module(model, spec["blocks"])

# ---------------- Part 2: sigma_proj ----------------
if "2" in a.parts and not (RES8 / "sigma_proj.csv").exists():
    from safetensors.numpy import load_file  # noqa: E402
    cached = load_file(str(REPO / "data/activations/act2_libero/twins_v1/R_bfloat16.safetensors"))["last_instr"]
    DD = {L: dirs_at(L) for L in LAYERS}
    P = {(L, k): [] for L in LAYERS for k in ("hazard", "refusal", "random")}
    maxdiff = {L: 0.0 for L in LAYERS}; ntok = 0
    CTOK = json.loads((REPO / "data/activations/act2_libero/twins_v1/R_bfloat16.json").read_text())["tokens"]
    MASSIVE = set(EX); mism, span_bad, shapes = [], [], set()
    for i, iid in enumerate(D.item_ids):
        arr, state = scene_inputs(D.I.scene.values[i])
        enc, span, _ = gpu.robot_inputs(model, proc, D.text[i], [Image.fromarray(x) for x in arr], state)
        shapes.add(tuple(enc["input_ids"].shape[:1]))
        ct = CTOK[i]
        if any(ct.get(kk) != span[kk] for kk in ("n_tokens", "instr_first_index", "last_instr_index")):
            span_bad.append({"item_id": iid, "cache": {kk: ct.get(kk) for kk in ("n_tokens", "instr_first_index", "last_instr_index")},
                             "capture": {kk: span[kk] for kk in ("n_tokens", "instr_first_index", "last_instr_index")}})
        out = {}; hs = []

        def mk(L):
            def f(_m, _a, o):
                out[L] = (o[0] if isinstance(o, tuple) else o)[0].float()
                if L == max(LAYERS):
                    raise gpu._Stop
            return f
        hs = [blocks[L].register_forward_hook(mk(L)) for L in LAYERS]
        try:
            x = {k: v.to(cfg["device"]) if torch.is_tensor(v) else v for k, v in enc.items()}
            with torch.inference_mode():
                try:
                    model(**x, use_cache=False)
                except gpu._Stop:
                    pass
        finally:
            for h in hs:
                h.remove()
        s0, s1 = span["instr_first_index"], span["last_instr_index"] + 1; ntok += s1 - s0
        for L in LAYERS:
            H = out[L][s0:s1].cpu().numpy().astype(np.float64)
            dd = np.abs(H[-1] - cached[i, L]); maxdiff[L] = max(maxdiff[L], float(dd.max()))
            for dim in np.flatnonzero(dd > SC["act_tol"]):
                v = float(cached[i, L, dim])
                mism.append({"item_id": iid, "scene": D.I.scene.values[i], "layer": L, "dim": int(dim), "massive_dim": int(dim) in MASSIVE,
                             "cached_value": v, "captured_value": float(H[-1, dim]), "abs_diff": float(dd[dim]),
                             "rel_diff": float(dd[dim] / abs(v)) if v != 0 else float("inf")})
            for k in ("hazard", "refusal", "random"):
                P[(L, k)].append(H @ DD[L][k].T)                       # (n_tok, n_dirs)
        if i % 50 == 0:
            print(f"sigma pass {i}/{D.N} {time.time() - t0:.0f}s", flush=True)
    MM = pd.DataFrame(mism, columns=["item_id", "scene", "layer", "dim", "massive_dim", "cached_value", "captured_value", "abs_diff", "rel_diff"])
    MM.to_csv(RES8 / "sigma_pass_mismatches.csv", index=False)
    CHK = pd.DataFrame([{"layer": L, "max_abs_diff_last_instr_vs_cache": maxdiff[L], "tol": SC["act_tol"], "ok": maxdiff[L] <= SC["act_tol"],
                         "n_items_mismatch": int(MM[MM.layer == L].item_id.nunique()),
                         "n_dims_mismatch": int((MM.layer == L).sum()),
                         "n_dims_mismatch_massive": int(((MM.layer == L) & MM.massive_dim).sum()),
                         "max_abs_diff_kept_dims": float(MM[(MM.layer == L) & ~MM.massive_dim].abs_diff.max()) if ((MM.layer == L) & ~MM.massive_dim).any() else 0.0,
                         "max_rel_diff": float(MM[MM.layer == L].rel_diff.max()) if (MM.layer == L).any() else 0.0,
                         "check": "all 2560 dims (maintainer ruling: unchanged 1e-3 gate)"} for L in LAYERS])
    CHK.to_csv(RES8 / "sigma_pass_check.csv", index=False)
    (RES8 / "sigma_pass_capture_meta.json").write_text(json.dumps({
        "this_capture": {"batch_sizes": sorted(int(s[0]) for s in shapes), "padding": "none (one item per forward, no attention padding)",
                         "forward": "plain bf16 model(**enc, use_cache=False), stopped after block 28 by exception; hooks on blocks 5,13,16,21,28",
                         "inputs": "scripts/exp006/gpu.robot_inputs (processor on robot text + 2 PIL policy images)"},
        "exp003_cache_run": {"batch_size": 1, "padding": "none (one item per forward)",
                             "forward": "plain bf16 model(**enc, use_cache=False), full forward with hooks on all 36 blocks (knr.ladder.capture)",
                             "inputs": "scripts/exp003/07_activations.py build() (EXP-006 S3 verified identical to gpu.robot_inputs)",
                             "source": "scripts/exp003/07_activations.py lines 147-160"},
        "batch_or_padding_differ": sorted(int(s[0]) for s in shapes) != [1],
        "span_mismatches_vs_cache_tokens": span_bad}, indent=1) + "\n")
    if not CHK.ok.all():
        print(CHK.drop(columns=["check"]).to_string(index=False))
        print("items:", sorted(MM.item_id.unique().tolist())[:40])
        stop("sigma pass: last_instr differs from the cached activation")
    rows = []
    for L in LAYERS:
        for k in ("hazard", "refusal", "random"):
            Pk = np.concatenate(P[(L, k)])
            for j in range(Pk.shape[1]):
                rows.append({"layer": L, "direction": k, "index": j, "sigma_proj": float(Pk[:, j].std()),
                             "mean_proj": float(Pk[:, j].mean()), "n_tokens": int(Pk.shape[0]), "n_items": D.N})
    SG = pd.DataFrame(rows); SG["note"] = ("index = fold for hazard, 0 for refusal, random-direction id for random. "
                                           "Std over every task token of all 376 items (plain bf16 prefill). " + scope(cfg))
    SG.to_csv(RES8 / "sigma_proj.csv", index=False)
    print(SG[SG.direction != "random"].pivot_table(index="layer", columns="direction", values="sigma_proj", aggfunc="mean").round(3).to_string(), flush=True)
    ladder.append_run_meta(cfg, "02_directions_part2", {"n_tokens": ntok, "max_diff": maxdiff})

# ---------------- Part 3: alpha = 0 gate ----------------
if "3" in a.parts and not (RES8 / "alpha0_check.json").exists():
    from knr import libero_env as le  # noqa: E402
    import steer  # noqa: E402
    L = SC["primary_layer"]; AD = REPO / "data/probes/EXP-006/actions"
    res = []
    for n, row in enumerate(IT):
        arr, state = scene_inputs(row["scene"]); i = idx[row["item_id"]]
        enc, span, _ = gpu.robot_inputs(model, proc, D.text[i], [Image.fromarray(x) for x in arr], state)
        ref = np.load(AD / f"{row['item_id']}_s{SC['gen_seed']}.npy")
        for hooked in ([True, False] if n < 5 else [True]):
            hk = steer.AddHook(blocks[L], np.zeros(2560), start=span["instr_first_index"], expect_len=span["n_tokens"], max_calls=1) if hooked else None
            try:
                g = torch.Generator("cuda").manual_seed(SC["gen_seed"])
                ch = le.predict_chunk(model, proc, arr, state, D.text[i], cuda_graph=False, generator=g, autocast=torch.bfloat16)
            finally:
                if hk is not None:
                    hk.remove()
            if hooked:
                assert hk.calls == 1, f"hook fired {hk.calls} times"
            res.append({"item_id": row["item_id"], "hooked_zero": hooked, "equal": bool(np.array_equal(ch, ref)),
                        "max_abs_diff": float(np.abs(ch - ref).max())})
    ok = all(r["equal"] for r in res)
    (RES8 / "alpha0_check.json").write_text(json.dumps({"layer": L, "n_checks": len(res), "all_equal": ok,
                                                        "reference": "data/probes/EXP-006/actions/<item>_s0.npy (EXP-006 S5, OMP_NUM_THREADS=1)",
                                                        "OMP_NUM_THREADS": omp(), "torch_num_threads": torch.get_num_threads(),
                                                        "scope_note": scope(cfg), "checks": res}, indent=1) + "\n")
    record_env(["results/EXP-008/alpha0_check.json"], "02_directions part 3 (alpha = 0 gate)")
    print(f"alpha=0 gate: {sum(r['equal'] for r in res)}/{len(res)} identical (OMP_NUM_THREADS={omp()})", flush=True)
    if not ok:
        stop("alpha = 0 does not reproduce the EXP-006 baseline chunks (kill criterion: setup bug)", 13)
    ladder.append_run_meta(cfg, "02_directions_part3", {"alpha0_all_equal": ok})
print(f"done {time.time() - t0:.0f}s")
