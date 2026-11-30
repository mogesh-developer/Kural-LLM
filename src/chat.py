"""
Kural-Chat 98M: Interactive Terminal Chat
========================================
Interactive chat with repetition penalty, top-p, and top-k sampling
for natural Tamil conversation without repetitive loops.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from src.train_sft import SFTGPTConfig, MiniGPT


def load_model(checkpoint_path="checkpoints_kural_chat/best.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    gpt_cfg = SFTGPTConfig()
    model = MiniGPT(gpt_cfg).to(device)

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    print(f"📥 Loading Checkpoint: {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = Tokenizer.from_file("tokenizer.json")
    print("✅ Model & Tokenizer loaded cleanly!")
    return model, tokenizer, device


def generate_response(
    model,
    tokenizer,
    device,
    user_prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.85,
    repetition_penalty: float = 1.25,
):
    formatted = f"### Instruction:\n{user_prompt}\n\n### Response:\n"
    ids = tokenizer.encode(formatted).ids
    input_len = len(ids)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tokenizer.token_to_id("[EOS]")

    with torch.no_grad():
        for _ in range(max_new_tokens):
            x_cond = x[:, -1024:]
            logits = model(x_cond)[:, -1, :] / max(1e-5, temperature)

            # 1. Repetition penalty on newly generated tokens
            if repetition_penalty != 1.0 and x.size(1) > input_len:
                gen_tokens = set(x[0, input_len:].tolist())
                for t in gen_tokens:
                    if logits[0, t] > 0:
                        logits[0, t] /= repetition_penalty
                    else:
                        logits[0, t] *= repetition_penalty

            # 2. Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            # 3. Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, 1)

            if next_tok.item() == eos_id:
                break
            x = torch.cat([x, next_tok], dim=1)

    full = tokenizer.decode(x[0].tolist())
    ans = full.split("### Response:\n")[-1].strip()
    return ans


def main():
    print("=" * 65)
    print("🤖 KURAL-CHAT 98M: INTERACTIVE TAMIL CHAT")
    print("=" * 65)
    model, tokenizer, device = load_model()

    print("\n💡 Type your question in Tamil or English and press Enter.")
    print("   Type 'exit' or 'quit' to end.\n" + "-" * 65)

    while True:
        try:
            user_input = input("\n👤 நீங்கல் (User): ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("👋 விடைபெறுகிறேன்!")
                break

            response = generate_response(model, tokenizer, device, user_input)
            print(f"🤖 குறள்-Chat: {response}")
        except KeyboardInterrupt:
            print("\n👋 விடைபெறுகிறேன்!")
            break


if __name__ == "__main__":
    main()

