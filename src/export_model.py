"""
Step 1: Clean Production Model Exporter
======================================
Strips training metadata and exports lightweight BF16 inference weights (~196MB).
"""

import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train_sft import SFTGPTConfig, MiniGPT


def export_clean_model():
    input_path = REPO_ROOT / "checkpoints_kural_chat" / "best.pt"
    output_dir = REPO_ROOT / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "kural_chat_final.pt"

    print("=" * 65)
    print("📦 EXPORTING CLEAN PRODUCTION CHAT MODEL...")
    print("=" * 65)

    if not input_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found at: {input_path}")

    print(f"📥 Loading raw checkpoint from: {input_path} ...")
    raw_ckpt = torch.load(input_path, map_location="cpu", weights_only=False)

    cfg = SFTGPTConfig()
    state_dict = raw_ckpt["model"]

    # Convert all weights to BF16 (50% smaller file size, fast on GPU)
    print("⚡ Converting weights to BF16 format ...")
    clean_state_dict = {}
    for k, v in state_dict.items():
        clean_state_dict[k] = v.to(torch.bfloat16)

    payload = {
        "model_name": "Kural-Chat-98M",
        "version": "1.0-sft",
        "context_length": cfg.context_length,
        "vocab_size": cfg.vocab_size,
        "config": {
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "n_embd": cfg.n_embd,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "dropout": 0.0,
        },
        "model": clean_state_dict,
    }

    print(f"💾 Saving clean model to: {output_path} ...")
    torch.save(payload, output_path)

    raw_mb = input_path.stat().st_size / (1024 * 1024)
    clean_mb = output_path.stat().st_size / (1024 * 1024)

    print("\n✅ EXPORT SUCCESSFUL!")
    print(f"   Raw Checkpoint Size : {raw_mb:.2f} MB")
    print(f"   Clean Production Size: {clean_mb:.2f} MB (Saved {raw_mb - clean_mb:.2f} MB!)")
    print("=" * 65)


if __name__ == "__main__":
    export_clean_model()
