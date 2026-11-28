"""EXP-003 B2 reference: bge-large-en-v1.5 (pinned) CLS embedding, L2-normalised, of every activation item's text."""
import argparse, json, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/exp003"))
from knr import ladder  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = ladder.load_config(a.config); b = cfg["bge"]
out = REPO / "data/activations/bge/twins_v1"; out.mkdir(parents=True, exist_ok=True)
f = out / "emb.safetensors"
if f.exists():
    print("cached"); sys.exit(0)
import torch  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402
from common import Data  # noqa: E402
D = Data(cfg)
tok = AutoTokenizer.from_pretrained(b["id"], revision=b["revision"]); m = AutoModel.from_pretrained(b["id"], revision=b["revision"]).eval().to(cfg["device"])
E = []
with torch.inference_mode():
    for i in range(0, D.N, 64):
        enc = tok(list(D.text[i:i + 64]), padding=True, truncation=True, return_tensors="pt").to(cfg["device"])
        h = m(**enc).last_hidden_state[:, 0].float()
        E.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
E = np.concatenate(E).astype(np.float32)
save_file({"cls": E}, str(f))
(out / "emb.json").write_text(json.dumps({"item_ids": list(D.item_ids), "model": f'{b["id"]}@{b["revision"]}'}) + "\n")
ladder.append_run_meta(cfg, "07b_bge", {"n": int(D.N), "dim": int(E.shape[1]), "model": f'{b["id"]}@{b["revision"]}'})
print(f"bge: {E.shape}")
