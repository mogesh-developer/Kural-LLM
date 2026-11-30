"""
Extract clean Tamil SFT pairs from train-00000-of-00001 (1).parquet (Aya Multilingual Dataset)
"""

import json
from pathlib import Path
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = REPO_ROOT / "data" / "sft" / "train-00000-of-00001 (1).parquet"
OUTPUT_FILE = REPO_ROOT / "data" / "sft" / "aya_tamil_sft.jsonl"

SYS_PROMPT = (
    "ஒரு பணியை எவ்வாறு நிறைவேற்ற வேண்டும் என்று கூறும் அறிவுரை கீழே உள்ளது. "
    "வேண்டுகோளைப் பொருத்தமாக நிறைவு செய்கின்ற பதில் ஒன்றை எழுதுக."
)

# Set to None to extract all clean Tamil samples, or an integer like 2500
MAX_SAMPLES = None


def main():
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Parquet file not found at: {PARQUET_PATH}")

    table = pq.read_table(
        str(PARQUET_PATH),
        columns=["inputs", "targets", "language_code"]
    )
    
    count = 0
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    inputs = table["inputs"].to_pylist()
    targets = table["targets"].to_pylist()
    lang_codes = table["language_code"].to_pylist()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for inp, tgt, lang in zip(inputs, targets, lang_codes):
            if lang != "tam" or not inp or not tgt:
                continue

            inst = inp.strip()
            out = tgt.strip()

            # Clean length filtering (instruction 5-300 chars, response 10-500 chars)
            if 5 < len(inst) < 300 and 10 < len(out) < 500:
                entry = {
                    "instruction": inst,
                    "input": "",
                    "output": out,
                    "text": f"{SYS_PROMPT}\n\n### Instruction:\n{inst}\n\n### Response:\n{out}\n",
                    "system_prompt": SYS_PROMPT,
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                count += 1

                if MAX_SAMPLES and count >= MAX_SAMPLES:
                    break

    print(f"Done! Extracted {count} clean Tamil SFT entries to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

