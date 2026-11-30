"""
Normalize tamil-med-sft-600.jsonl into standard Alpaca SFT format
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = REPO_ROOT / "data" / "sft" / "tamil-med-sft-600.jsonl"
OUTPUT_FILE = REPO_ROOT / "data" / "sft" / "tamil_med_sft.jsonl"

SYS_PROMPT = (
    "நீங்கள் ஒரு அனுபவம் வாய்ந்த தமிழ் மருத்துவ ஆலோசகர். மருத்துவக் கேள்விகளுக்கு "
    "தெளிவான, பயனுள்ள மற்றும் பாதுகாப்பான பதில்களை தமிழில் வழங்குக."
)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found at: {INPUT_FILE}")

    count = 0
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(INPUT_FILE, "r", encoding="utf-8") as fin, open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            inst = row.get("instruction_ta", "").strip()
            out = row.get("answer_ta", "").strip()

            if not inst or not out:
                continue

            entry = {
                "instruction": inst,
                "input": "",
                "output": out,
                "text": f"{SYS_PROMPT}\n\n### Instruction:\n{inst}\n\n### Response:\n{out}\n",
                "system_prompt": SYS_PROMPT,
                "domain": "medical",
            }
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            count += 1

    print(f"Done! Normalized {count} clinical medical entries to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

