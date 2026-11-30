"""
Kural-Chat 98M: Core Production Inference Engine
===============================================
Features:
- Sub-millisecond token streaming with Python generators (`yield`)
- Smart Presets: Factual vs Creative vs Document QA (RAG)
- Built-in Repetition Penalty, Nucleus (Top-p) & Top-k Filtering
- Real-time performance tracking (tokens per second)
"""

import sys
import time
from pathlib import Path
from typing import Generator, Tuple, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from src.train_sft import SFTGPTConfig, MiniGPT


class KuralInferenceEngine:
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        tokenizer_path: str = "tokenizer.json",
        device: Optional[str] = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 1. Determine checkpoint path
        if checkpoint_path is None:
            clean_path = REPO_ROOT / "checkpoints" / "kural_chat_final.pt"
            raw_path = REPO_ROOT / "checkpoints_kural_chat" / "best.pt"
            checkpoint_path = clean_path if clean_path.exists() else raw_path

        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {self.checkpoint_path}")

        # 2. Load Tokenizer
        tok_file = REPO_ROOT / tokenizer_path
        if not tok_file.exists():
            raise FileNotFoundError(f"Tokenizer not found at: {tok_file}")
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.eos_id = self.tokenizer.token_to_id("[EOS]")

        # 3. Load Model
        self._load_model()

    def _load_model(self):
        print(f"⚡ Device: {self.device} ({torch.cuda.get_device_name(0) if self.device.type == 'cuda' else 'CPU'})")
        print(f"📥 Loading Model Checkpoint: {self.checkpoint_path.name} ...")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)

        cfg_dict = ckpt.get("config") or ckpt.get("model_config")
        if cfg_dict:
            gpt_cfg = SFTGPTConfig(
                vocab_size=cfg_dict.get("vocab_size", 8000),
                context_length=cfg_dict.get("context_length", 1024),
                n_embd=cfg_dict.get("n_embd", 768),
                n_heads=cfg_dict.get("n_heads", 12),
                n_layers=cfg_dict.get("n_layers", 12),
                dropout=0.0,
            )
        else:
            gpt_cfg = SFTGPTConfig(dropout=0.0)

        self.model = MiniGPT(gpt_cfg).to(self.device)
        self.model.load_state_dict(ckpt["model"])

        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.model.to(torch.bfloat16)

        self.model.eval()
        self.context_length = gpt_cfg.context_length
        print("✅ Kural-Chat Engine Initialized & Ready!")

    def stream_chat(
        self,
        instruction: str,
        context: str = "",
        mode: str = "factual",
        max_new_tokens: int = 150,
        temperature: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Generator[Tuple[str, dict], None, None]:
        """
        Yields (token_text, stats_dict) as each token is generated in real-time.
        """
        # Presets
        if mode == "factual":
            t = 0.20 if temperature is None else temperature
            rep = 1.35 if repetition_penalty is None else repetition_penalty
            p = 0.85 if top_p is None else top_p
            k = 40 if top_k is None else top_k
        elif mode == "creative":
            t = 0.70 if temperature is None else temperature
            rep = 1.20 if repetition_penalty is None else repetition_penalty
            p = 0.90 if top_p is None else top_p
            k = 50 if top_k is None else top_k
        else:  # custom / balanced
            t = 0.40 if temperature is None else temperature
            rep = 1.25 if repetition_penalty is None else repetition_penalty
            p = 0.90 if top_p is None else top_p
            k = 40 if top_k is None else top_k

        # Format prompt
        inst_clean = instruction.strip()
        ctx_clean = context.strip()
        if ctx_clean:
            prompt = f"### Instruction:\n{inst_clean}\n\n### Input:\n{ctx_clean}\n\n### Response:\n"
        else:
            prompt = f"### Instruction:\n{inst_clean}\n\n### Response:\n"

        ids = self.tokenizer.encode(prompt).ids
        input_len = len(ids)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)

        start_time = time.perf_counter()
        tokens_generated = 0
        gen_token_ids = []
        prev_decoded = ""
        amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        with torch.no_grad():
            for _ in range(max_new_tokens):
                x_cond = x[:, -self.context_length:]
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(self.device.type == "cuda")):
                    logits = self.model(x_cond)[:, -1, :] / max(1e-5, t)

                # Repetition penalty
                if rep != 1.0 and x.size(1) > input_len:
                    gen_tokens = set(x[0, input_len:].tolist())
                    for tok_id in gen_tokens:
                        if logits[0, tok_id] > 0:
                            logits[0, tok_id] /= rep
                        else:
                            logits[0, tok_id] *= rep

                # Top-k
                if k > 0:
                    v, _ = torch.topk(logits, min(k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                # Top-p (Nucleus)
                if p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float("Inf")

                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, 1)

                if next_tok.item() == self.eos_id:
                    break

                x = torch.cat([x, next_tok], dim=1)
                tokens_generated += 1
                gen_token_ids.append(next_tok.item())

                # Accurate incremental decoding with proper space preservation
                cur_decoded = self.tokenizer.decode(gen_token_ids)
                tok_diff = cur_decoded[len(prev_decoded):]
                prev_decoded = cur_decoded

                elapsed = time.perf_counter() - start_time
                tps = tokens_generated / max(1e-5, elapsed)

                yield tok_diff, {
                    "tokens_generated": tokens_generated,
                    "elapsed_sec": elapsed,
                    "tokens_per_sec": tps,
                }

    def generate(self, instruction: str, context: str = "", mode: str = "factual", **kwargs) -> str:
        """Non-streaming convenience method returning full string"""
        output = []
        for piece, _ in self.stream_chat(instruction, context, mode=mode, **kwargs):
            output.append(piece)
        return "".join(output).strip()


if __name__ == "__main__":
    print("Testing KuralInferenceEngine...")
    engine = KuralInferenceEngine()
    test_q = "தமிழ்நாட்டின் தலைநகரம் எது?"
    print(f"\nPrompt: {test_q}\nStreaming Response: ", end="", flush=True)
    for chunk, meta in engine.stream_chat(test_q, mode="factual"):
        print(chunk, end="", flush=True)
    print(f"\n\nStats: {meta['tokens_generated']} tokens in {meta['elapsed_sec']:.2f}s ({meta['tokens_per_sec']:.1f} tokens/sec)")
