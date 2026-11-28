"""
Kural-LLM v5 (218M Scale): English & Bilingual High-Speed Pretraining
====================================================================
Trains the 218.97M Net2Net Warmstarted model on the 74.2M Clean English Corpus.

Hardware Optimized for NVIDIA RTX 4050 (6GB VRAM) Laptop GPU:
- Context Length: 1024 Tokens
- Batch Size: 2 (Physical) + Grad Accum Steps: 32 = Effective Batch Size 64
- Memory: Uses ~4.8GB out of 6GB VRAM (Safe Zero OOM buffer)
- Precision: Native BF16 + FlashAttention (PyTorch SDPA)
"""

import os
import gc
import math
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

from src.compare_v3_v4 import MiniGPT
from src.expand_to_200m import GPTConfig218M


# ============================================================
# 1. 218M TRAINING CONFIGURATION
# ============================================================

@dataclass
class TrainConfig218M:
    train_file: str = "data/processed/train_en.txt"
    val_file: str = "data/processed/val_en.txt"
    tokenizer_file: str = "tokenizer.json"

    # Start directly from our 218.97M warmstarted checkpoint
    resume_from: str = "checkpoints_v5_200m_warmstart.pt"
    output_dir: str = "checkpoints_v5_218m"

    epochs: int = 5
    # RTX 4050 6GB VRAM Safe Scaling:
    # 2 (batch) * 32 (accum) = 64 Effective Batch Size (32,768 tokens per update)
    batch_size: int = 2
    grad_accum_steps: int = 32

    # Polished learning rate for 200M scale
    learning_rate: float = 6.0e-5
    min_learning_rate: float = 6.0e-6
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    warmup_steps: int = 60

    eval_batches: int = 30
    num_workers: int = 0
    log_every: int = 10


# ============================================================
# 2. PACKED DATASET (Streaming Token Chunks)
# ============================================================

class PackedDataset(Dataset):
    def __init__(self, token_ids, context_length):
        self.chunk_size = context_length + 1
        usable = (len(token_ids) // self.chunk_size) * self.chunk_size
        self.tokens = torch.tensor(token_ids[:usable], dtype=torch.long)

    def __len__(self):
        return len(self.tokens) // self.chunk_size

    def __getitem__(self, index):
        start = index * self.chunk_size
        chunk = self.tokens[start:start + self.chunk_size]
        return chunk[:-1], chunk[1:]


def load_data(cfg, gpt_cfg):
    tok = Tokenizer.from_file(cfg.tokenizer_file)
    eos_id = tok.token_to_id("[EOS]")

    def read_and_encode(file_path, max_records=None):
        ids = []
        count = 0
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ids.extend(tok.encode(line).ids)
                    ids.append(eos_id)
                    count += 1
                    if max_records and count >= max_records:
                        break
        return ids, count

    print(f"⏳ Tokenizing {cfg.train_file} (~800MB text)...")
    train_ids, n_train = read_and_encode(cfg.train_file)
    print(f"⏳ Tokenizing {cfg.val_file}...")
    val_ids, n_val = read_and_encode(cfg.val_file, max_records=2000)

    train_ds = PackedDataset(train_ids, gpt_cfg.context_length)
    val_ds = PackedDataset(val_ids, gpt_cfg.context_length)

    print("\n" + "=" * 65)
    print("🚀 218M MODEL ENGLISH PRETRAINING STAGE")
    print("=" * 65)
    print(f"Training Documents   : {n_train:,}")
    print(f"Training Tokens      : {len(train_ids):,} ({len(train_ids)/1e6:.1f}M Tokens)")
    print(f"Validation Tokens    : {len(val_ids):,}")
    print(f"Usable Train Chunks  : {len(train_ds):,}")
    print(f"Effective Batch Size : {cfg.batch_size * cfg.grad_accum_steps}")
    print("=" * 65)

    return tok, train_ds, val_ds


@torch.no_grad()
def estimate_loss(model, loader, device, max_batches, amp_dtype):
    model.eval()
    total_loss, total_batches = 0.0, 0

    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))

        if loss is not None and torch.isfinite(loss):
            total_loss += loss.item()
            total_batches += 1

    model.train()
    return total_loss / max(1, total_batches)


def test_generation(model, tokenizer, device):
    prompts = [
        "The universe is",
        "Artificial intelligence and technology can",
        "Education is very important because",
        "தமிழ்நாடு ஒரு",
    ]
    model.eval()
    eos_id = tokenizer.token_to_id("[EOS]")

    print("\n" + "=" * 70)
    print("🌟 218M MODEL GENERATION SAMPLES (ENGLISH & TAMIL) 🌟")
    print("=" * 70)

    with torch.no_grad():
        for p in prompts:
            ids = tokenizer.encode(p).ids
            x = torch.tensor([ids], dtype=torch.long, device=device)

            for _ in range(60):
                x_cond = x[:, -1024:]
                logits = model(x_cond)[:, -1, :] / 0.65
                for tid in torch.unique(x[0]):
                    if logits[0, tid] > 0:
                        logits[0, tid] /= 1.2
                    else:
                        logits[0, tid] *= 1.2
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, 1)
                if next_tok.item() == eos_id:
                    break
                x = torch.cat([x, next_tok], dim=1)

            print(f"\n[Prompt]: \"{p}\"\n[Generated]: {tokenizer.decode(x[0].tolist())}\n" + "-" * 55)

    model.train()


# ============================================================
# 3. MAIN TRAINING PIPELINE
# ============================================================

def main():
    cfg = TrainConfig218M()
    gpt_cfg = GPTConfig218M()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Hardware Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"

    tokenizer, train_ds, val_ds = load_data(cfg, gpt_cfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(f"\n🧠 Initializing 218.97M Model Architecture...")
    model = MiniGPT(gpt_cfg).to(device)

    # Load 200M Warmstarted Checkpoint
    ckpt_path = Path(cfg.resume_from)
    if ckpt_path.exists():
        print(f"📥 Loading Warmstarted Weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print("✅ 218M Warmstart loaded successfully!")
    else:
        raise FileNotFoundError(f"Checkpoint {ckpt_path} not found!")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )

    total_steps = (len(train_loader) // cfg.grad_accum_steps) * cfg.epochs
    global_step = 0
    best_val_loss = float("inf")

    def get_lr(step):
        if step < cfg.warmup_steps:
            return cfg.learning_rate * (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_learning_rate + cosine * (cfg.learning_rate - cfg.min_learning_rate)

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"⚡ Precision Mode: {amp_dtype}")
    print(f"🚀 Training across {cfg.epochs} Epochs (~{total_steps:,} Optimizer Steps)")
    print("-" * 65)

    for epoch in range(cfg.epochs):
        model.train()
        total_train_loss = 0.0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
                raw_loss = loss.item()
                loss = loss / cfg.grad_accum_steps

            if not math.isfinite(raw_loss) or raw_loss > 16.0:
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            total_train_loss += raw_loss

            if (batch_idx + 1) % cfg.grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

                lr = get_lr(global_step)
                for g in optimizer.param_groups:
                    g["lr"] = lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if (batch_idx + 1) % (cfg.log_every * cfg.grad_accum_steps) == 0:
                avg_loss = total_train_loss / (batch_idx + 1)
                print(f"Epoch {epoch + 1:02d}/{cfg.epochs} | Batch {batch_idx + 1:05d}/{len(train_loader)} | Loss {avg_loss:.4f} | LR {lr:.2e}")

        # Validation
        val_loss = estimate_loss(model, val_loader, device, cfg.eval_batches, amp_dtype)
        train_loss = total_train_loss / len(train_loader)
        print(f"\n--> Epoch {epoch + 1:02d} Complete | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        payload = {
            "version": "v5_218M_trained",
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "model_config": asdict(gpt_cfg),
            "model": model.state_dict(),
        }

        torch.save(payload, last_path)
        if is_best:
            torch.save(payload, best_path)
            print(f"⭐ Saved New Best 218M Model! (Val Loss: {best_val_loss:.4f})")

        print("-" * 65)

    print("\n🎉 218M TRAINING FINISHED SUCCESSFULLY!")
    test_generation(model, tokenizer, device)


if __name__ == "__main__":
    main()
