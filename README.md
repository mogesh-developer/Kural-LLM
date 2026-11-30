---
language:
- ta
license: mit
library_name: pytorch
tags:
- causal-lm
- text-generation
- tamil
- indic-nlp
- gpt
- from-scratch
datasets:
- custom
metrics:
- perplexity
- loss
pipeline_tag: text-generation
widget:
- text: "தமிழ்நாடு ஒரு"
- text: "இயற்கை என்பது"
- text: "தொழில்நுட்பம் நம் அன்றாட வாழ்க்கையில்"
---

# 📜 Kural-LLM: Decoder-Only Tamil Language Model

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Kural--LLM-yellow)](https://huggingface.co/mogesh2004/Kural-LLM)
[![GitHub License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Kural-LLM** is an open-source, decoder-only causal language model trained natively from scratch for the Tamil language. Built with a custom BPE tokenizer optimized for Tamil unicode morphology and a scalable Transformer architecture.

🔗 **Pre-trained Weights & Model Hub:** [huggingface.co/mogesh2004/Kural-LLM](https://huggingface.co/mogesh2004/Kural-LLM)

---

## 🏛️ Model Specifications

| Attribute | Kural-LLM (v3 Base) | Kural-LLM (v4 Stage 3 - Latest Best) |
| :--- | :--- | :--- |
| **Parameters** | **54.68 Million** | **91.59 Million** (97.74M Total) |
| **Hidden Dim ($d_{model}$)** | 640 | 768 |
| **Layers ($N$)** | 10 | 12 |
| **Attention Heads ($H$)** | 10 | 12 |
| **Context Length** | 512 tokens | 512 tokens |
| **Vocab Size** | 16,000 (Byte-level BPE) | 8,000 (Byte-level BPE) |
| **Trained Tokens** | 611 Million Tokens | **1.48+ Billion Tokens** 🚀 |
| **Optimizer Updates** | 18,645 Steps | **45,269 Steps** |
| **Best Val Loss** | 3.6623 (Step 18,645) | **3.4959** (Global Step 45,269) 🏆 |
| **Perplexity** | ~38.9 | **~32.9** |
| **Activation** | GELU (tanh approximate) | GELU (tanh approximate) |
| **Attention** | FlashAttention (PyTorch SDPA) | FlashAttention (PyTorch SDPA) |

---

## 🚀 Key Features

- **Native Tamil Tokenizer:** Custom byte-level Byte-Pair Encoding (BPE) trained natively on Tamil text with full vowel-consonant composition.
- **Pre-training from Scratch:** Step-by-step progressive pre-training with Cosine Annealing learning rate schedules and gradient clipping across 3 major stages (up to 45,269 steps).
- **High Stability:** Reached a solid validation loss of **3.4959** on unseen held-out validation data.
- **Net2Net Architecture Scaling:** Successfully expanded from 54M to 91.6M parameters preserving existing representations.
- **Interactive UI & Streaming:** Integrated local Streamlit/Gradio web interface and streaming chat interface.

---

## 📁 Repository Structure

```text
├── configs/              # Model and training configuration files
├── src/
│   ├── dataset.py        # Tokenized chunk packing & PyTorch DataLoaders
│   ├── model.py          # Causal Self-Attention, MLP & Transformer blocks
│   ├── train.py          # Multi-stage training loop with AMP
│   ├── train_sft.py      # Instruction fine-tuning / SFT trainer
│   ├── generate.py       # Text sampling (Top-k, temperature, repetition penalty)
│   ├── chat.py           # CLI interactive chat interface
│   ├── chat_stream.py    # Streaming generation engine
│   ├── web_ui.py         # Web demo interface
│   ├── preprocess.py     # Text normalization and deduplication
│   └── upload_hf.py      # Hugging Face hub synchronization tool
├── tokenizer.json        # Trained BPE Tokenizer
├── requirements.txt      # Project dependencies
└── README.md
```

---

## 🛠️ Quick Start

### 1. Installation
```bash
git clone https://github.com/mogesh-developer/Kural-LLM.git
cd Kural-LLM
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Pre-trained Model Weights
You can download the latest v4 Stage 3 model weights directly from Hugging Face:
```bash
python -m src.upload_hf --download --repo-id mogesh2004/Kural-LLM
```
Or manually download `pytorch_model.bin` and `config.json` from [Hugging Face Hub](https://huggingface.co/mogesh2004/Kural-LLM).

### 3. Generate Tamil Text
```bash
python -m src.generate --checkpoint checkpoints_v4_stage3/best.pt --prompt "தமிழ்நாடு ஒரு"
```

### 4. Interactive Chat
```bash
python -m src.chat --checkpoint checkpoints_v4_stage3/best.pt
```

---

## 📜 License
This project is licensed under the MIT License.
