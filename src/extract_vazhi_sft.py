"""
Extract and normalize vazhi-tamil-sft-v5_2-train.json from ChatML to standard Alpaca SFT format
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = REPO_ROOT / "data" / "sft" / "vazhi-tamil-sft-v5_2-train.json"
OUTPUT_FILE = REPO_ROOT / "data" / "sft" / "vazhi_tamil_sft.jsonl"

SYS_PROMPT = (
    "நீங்கள் வழி (VAZHI), தமிழ்நாட்டு மக்களுக்கான AI உதவியாளர். "
    "நீங்கள் தமிழில் பதிலளிப்பீர்கள்."
)

USER_PATTERN = re.compile(r"<\|im_start\|>user\s*\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL)
ASSISTANT_PATTERN = re.compile(r"<\|im_start\|>assistant\s*\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL)
SYSTEM_PATTERN = re.compile(r"<\|im_start\|>system\s*\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found at: {INPUT_FILE}")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
        for item in data:
            raw_text = item.get("text", "")
            if not raw_text:
                continue

            user_match = USER_PATTERN.search(raw_text)
            asst_match = ASSISTANT_PATTERN.search(raw_text)

            if not user_match or not asst_match:
                continue

            inst = user_match.group(1).strip()
            out = asst_match.group(1).strip()

            sys_match = SYSTEM_PATTERN.search(raw_text)
            sys_text = sys_match.group(1).strip() if sys_match else SYS_PROMPT

            if not inst or not out:
                continue

            entry = {
                "instruction": inst,
                "input": "",
                "output": out,
                "text": f"{sys_text}\n\n### Instruction:\n{inst}\n\n### Response:\n{out}\n",
                "system_prompt": sys_text,
                "category": item.get("category", ""),
                "source": item.get("source", ""),
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1

    print(f"Done! Converted {count} Vazhi SFT entries to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

