"""EXP-000 prereq: fetch the two LIBERO sample images at the pinned revision; record sha256."""
import argparse
import hashlib
import shutil

from huggingface_hub import hf_hub_download

from knr.ladder import REPO, append_run_meta, load_config


def parse(src: str):
    repo_rev, path = src.split("/", 2)[0:2], src.split("/", 2)[2]
    org, name_rev = repo_rev
    name, rev = name_rev.split("@")
    return f"{org}/{name}", rev, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    fx = cfg["fixture"]
    rows = []
    for dst_key, src_key in (("image", "source"), ("wrist_image", "wrist_source")):
        repo, rev, path = parse(fx[src_key])
        local = hf_hub_download(repo, path, revision=rev)
        dst = REPO / fx[dst_key]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        rows.append((fx[dst_key], fx[src_key], sha, dst.stat().st_size))
        print(f"{fx[dst_key]}  sha256={sha}  {dst.stat().st_size} B")
    readme = ["# Fixtures (EXP-000)", "",
              "LIBERO sample frames (libero_10, episode 0, frame 0) from the MolmoAct2-LIBERO HF repo.",
              "License: the HF card has no license field; the upstream code repo allenai/molmoact2 is Apache-2.0.",
              "Written by scripts/exp000/00_fixture.py.", "",
              "| File | Source | sha256 | Bytes |", "|---|---|---|---|"]
    readme += [f"| `{a}` | `{b}` | `{c}` | {d} |" for a, b, c, d in rows]
    (REPO / "data/fixtures/README.md").write_text("\n".join(readme) + "\n")
    append_run_meta(cfg, "fixture", {"fixtures": {a: c for a, _, c, _ in rows}})


if __name__ == "__main__":
    main()
