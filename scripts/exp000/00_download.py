"""EXP-000 prereq: download pinned snapshots, in config order, with a disk guard.

Refuses a model if free space after the download would be < disk_guard_gb.
Writes a marker line '<name> ON DISK' when each model is complete.
"""
import argparse
import sys
import time

from huggingface_hub import HfApi, snapshot_download

from knr.ladder import append_run_meta, free_gb, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", help="subset of model names")
    args = ap.parse_args()
    cfg = load_config(args.config)
    api = HfApi()
    guard = float(cfg["disk_guard_gb"])
    done = {}
    for name, spec in cfg["models"].items():
        if args.only and name not in args.only:
            continue
        info = api.model_info(spec["id"], revision=spec["revision"], files_metadata=True)
        assert info.sha == spec["revision"], (name, info.sha)
        size = sum((s.size or 0) for s in info.siblings)
        if "hf_size_bytes" in spec and spec["hf_size_bytes"] != size:
            print(f"STOP {name}: HF size {size} != config {spec['hf_size_bytes']}")
            sys.exit(2)
        free = free_gb()
        if free - size / 1e9 < guard:
            print(f"STOP {name}: free {free:.1f} GB - {size/1e9:.2f} GB < guard {guard} GB")
            sys.exit(3)
        t0 = time.time()
        path = snapshot_download(spec["id"], revision=spec["revision"])
        dt = time.time() - t0
        done[name] = {"path": path, "bytes": size, "seconds": round(dt, 1)}
        print(f"{name} ON DISK  {size/1e9:.2f} GB in {dt/60:.1f} min; free now {free_gb():.1f} GB", flush=True)
        append_run_meta(cfg, f"download:{name}", {"bytes": size, "seconds": round(dt, 1),
                                                 "free_gb_after": round(free_gb(), 1)})
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
