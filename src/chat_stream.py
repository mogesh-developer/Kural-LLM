"""
Kural-Chat 98M: Real-Time Interactive Streaming CLI
==================================================
Features:
- Real-time token streaming with typing effect
- Dynamic mode switching (/factual, /creative, /rag)
- Document QA (RAG) context input
- Live speed and token generation stats
"""

import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference_engine import KuralInferenceEngine


def print_banner():
    print("=" * 68)
    print("🤖 KURAL-CHAT 98M: REAL-TIME STREAMING CLI")
    print("=" * 68)
    print("💡 Commands:")
    print("   /factual   - Switch to Factual Mode (Accurate, Direct answers)")
    print("   /creative  - Switch to Creative Mode (Story, Poems, Advice)")
    print("   /rag       - Document QA Mode (Provide context text + question)")
    print("   /stats     - Toggle generation speed display on/off")
    print("   /clear     - Clear terminal screen")
    print("   /exit      - Exit chat")
    print("=" * 68)


def main():
    print_banner()
    engine = KuralInferenceEngine()

    current_mode = "factual"
    show_stats = True
    context_buffer = ""

    print(f"\n🟢 Current Mode: [{current_mode.upper()}] | Context: [None]")
    print("Start typing your Tamil question below:")

    while True:
        try:
            user_input = input("\n👤 நீங்கள் (User): ").strip()
            if not user_input:
                continue

            # Command handling
            if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
                print("👋 விடைபெறுகிறேன்! நன்றி!")
                break

            if user_input.lower() == "/clear":
                os.system("cls" if os.name == "nt" else "clear")
                print_banner()
                continue

            if user_input.lower() in ("/factual", "/f"):
                current_mode = "factual"
                print("🎯 Switched to FACTUAL MODE (Low temperature, high factual precision)")
                continue

            if user_input.lower() in ("/creative", "/c"):
                current_mode = "creative"
                print("🎨 Switched to CREATIVE MODE (Higher temperature for stories/dialogue)")
                continue

            if user_input.lower() == "/stats":
                show_stats = not show_stats
                print(f"📊 Speed Stats: {'ENABLED' if show_stats else 'DISABLED'}")
                continue

            if user_input.lower() == "/rag":
                print("\n📄 [RAG Context Mode] Paste your Tamil reference paragraph below, then press Enter:")
                context_buffer = input("Context: ").strip()
                if context_buffer:
                    print(f"✅ Context stored ({len(context_buffer)} chars). Now ask any question from this text!")
                else:
                    print("⚠️ Context cleared.")
                continue

            # Stream generation
            print(f"🤖 குறள்-Chat: ", end="", flush=True)

            last_meta = None
            for chunk, meta in engine.stream_chat(user_input, context=context_buffer, mode=current_mode):
                sys.stdout.write(chunk)
                sys.stdout.flush()
                last_meta = meta

            print()
            if show_stats and last_meta:
                gen_toks = last_meta.get("tokens_generated", 0)
                sec = last_meta.get("elapsed_sec", 0.0)
                tps = last_meta.get("tokens_per_sec", 0.0)
                print(f"   ⏱️ [{gen_toks} tokens in {sec:.2f}s | {tps:.1f} tokens/sec | Mode: {current_mode.upper()}]")

        except KeyboardInterrupt:
            print("\n👋 விடைபெறுகிறேன்!")
            break


if __name__ == "__main__":
    main()

