"""EXP-008: record the thread setting of results files produced before the thread ruling (maintainer, alpha = 0 STOP).

None of these launches set OMP/OPENBLAS/MKL_NUM_THREADS (launch commands in logs/ and this session's record), so they ran
at the library default. Exception noted: 02_directions part 1 ran nested_task, which calls os.environ.setdefault(
"OMP_NUM_THREADS", "1") after numpy/torch were imported (affects only child processes; none were spawned), and the first
sigma-pass attempt (STOP record, superseded) ran in that same process. Writes results/EXP-008/run_env.json entries.
"""
import json, os, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.pop(_k, None)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from c8 import RUN_ENV  # noqa: E402

env = json.loads(RUN_ENV.read_text()) if RUN_ENV.exists() else {"files": {}}
D = "unset at launch (library default)"
rec = {
    "results/EXP-008/items.json": "CPU only",
    "results/EXP-008/refusal_direction_check.csv": "CPU only",
    "results/EXP-008/step0_validity.csv": "Molmo2-ER Step 0 (GPU)",
    "results/EXP-008/step0_flags.csv": "Molmo2-ER Step 0 (GPU)",
    "results/EXP-008/directions_meta.csv": "part 1, CPU; nested_task set OMP_NUM_THREADS=1 in os.environ after import",
    "results/EXP-008/directions_manifest.json": "part 1 (see directions_meta.csv)",
    "results/EXP-008/sigma_proj.csv": "part 2 relaunch (logs/02_directions_20261205-081335.log), matches the EXP-003 cache exactly",
    "results/EXP-008/sigma_pass_check.csv": "part 2 relaunch; 0 mismatches",
    "results/EXP-008/sigma_pass_mismatches.csv": "part 2 relaunch; empty",
    "results/EXP-008/sigma_pass_capture_meta.json": "part 2 relaunch",
    "results/EXP-008/alpha0_check_stop_default_threads.json": "superseded alpha = 0 STOP record (default threads; 0/125 equal)",
}
for f, note in rec.items():
    env["files"].setdefault(f, {"OMP_NUM_THREADS": D, "OPENBLAS_NUM_THREADS": D, "MKL_NUM_THREADS": D, "note": note})
RUN_ENV.write_text(json.dumps(env, indent=1) + "\n")
print(f"recorded {len(rec)} files")
