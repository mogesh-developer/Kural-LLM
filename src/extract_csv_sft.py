"""
Extract and normalize Tamil QA CSV files:
1. tamil_qa_pairs.csv
2. TamilQA.csv
3. train.csv (Chaii Tamil subset)
"""

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SFT_DIR = REPO_ROOT / "data" / "sft"

SYS_PROMPT = (
    "ஒரு பணியை எவ்வாறு நிறைவேற்ற வேண்டும் என்று கூறும் அறிவுரை கீழே உள்ளது. "
    "வேண்டுகோளைப் பொருத்தமாக நிறைவு செய்கின்ற பதில் ஒன்றை எழுதுக."
)


def process_tamil_qa_pairs():
    in_file = SFT_DIR / "tamil_qa_pairs.csv"
    out_file = SFT_DIR / "tamil_qa_pairs_sft.jsonl"
    if not in_file.exists():
        print(f"File not found: {in_file}")
        return 0

    count = 0
    with open(in_file, "r", encoding="utf-8", errors="replace") as fin, open(out_file, "w", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        for row in reader:
            q = (row.get("question") or "").strip()
            ctx = (row.get("context") or "").strip()
            # Prefer rich enhanced_completion over short answer_text
            ans = (row.get("enhanced_completion") or row.get("answer_text") or "").strip()

            if not q or not ans:
                continue

            entry = {
                "instruction": q,
                "input": ctx,
                "output": ans,
                "text": f"{SYS_PROMPT}\n\n### Instruction:\n{q}\n\n### Input:\n{ctx}\n\n### Response:\n{ans}\n" if ctx else f"{SYS_PROMPT}\n\n### Instruction:\n{q}\n\n### Response:\n{ans}\n",
                "system_prompt": SYS_PROMPT,
                "source": "tamil_qa_pairs",
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1

    print(f"Processed tamil_qa_pairs.csv: {count} samples -> {out_file.name}")
    return count


def process_tamil_qa():
    in_file = SFT_DIR / "TamilQA.csv"
    out_file = SFT_DIR / "tamilqa_sft.jsonl"
    if not in_file.exists():
        print(f"File not found: {in_file}")
        return 0

    count = 0
    with open(in_file, "r", encoding="utf-8", errors="replace") as fin, open(out_file, "w", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        for row in reader:
            q = (row.get("question") or "").strip()
            ctx = (row.get("context") or "").strip()
            ans = (row.get("text") or "").strip()

            if not q or not ans:
                continue

            entry = {
                "instruction": q,
                "input": ctx,
                "output": ans,
                "text": f"{SYS_PROMPT}\n\n### Instruction:\n{q}\n\n### Input:\n{ctx}\n\n### Response:\n{ans}\n" if ctx else f"{SYS_PROMPT}\n\n### Instruction:\n{q}\n\n### Response:\n{ans}\n",
                "system_prompt": SYS_PROMPT,
                "source": "tamilqa",
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1

    print(f"Processed TamilQA.csv: {count} samples -> {out_file.name}")
    return count


def process_chaii_train():
    in_file = SFT_DIR / "train.csv"
    out_file = SFT_DIR / "chaii_tamil_sft.jsonl"
    if not in_file.exists():
        print(f"File not found: {in_file}")
        return 0

    count = 0
    with open(in_file, "r", encoding="utf-8", errors="replace") as fin, open(out_file, "w", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        for row in reader:
            lang = (row.get("language") or "").strip().lower()
            if lang != "tamil":
                continue

            q = (row.get("question") or "").strip()
            ctx = (row.get("context") or "").strip()
            ans = (row.get("answer_text") or "").strip()

            if not q or not ans:
                continue

            entry = {
                "instruction": q,
                "input": ctx,
                "output": ans,
                "text": f"{SYS_PROMPT}\n\n### Instruction:\n{q}\n\n### Input:\n{ctx}\n\n### Response:\n{ans}\n" if ctx else f"{SYS_PROMPT}\n\n### Instruction:\n{q}\n\n### Response:\n{ans}\n",
                "system_prompt": SYS_PROMPT,
                "source": "chaii_tamil",
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1

    print(f"Processed train.csv (Tamil): {count} samples -> {out_file.name}")
    return count


def main():
    print("=" * 60)
    print("Extracting Tamil QA CSV datasets...")
    print("=" * 60)
    c1 = process_tamil_qa_pairs()
    c2 = process_tamil_qa()
    c3 = process_chaii_train()
    print("-" * 60)
    print(f"Total extracted from 3 CSVs: {c1 + c2 + c3} samples")


if __name__ == "__main__":
    main()

