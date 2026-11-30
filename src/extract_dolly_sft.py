"""
Extract clean Tamil SFT pairs from Dolly.parquet
"""

import json
from pathlib import Path
import pyarrow.parquet as pq

# File Paths (relative to repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = REPO_ROOT / "data" / "sft" / "Dolly.parquet"
OUTPUT_FILE = REPO_ROOT / "data" / "sft" / "dolly_tamil_sft.jsonl"

SYS_PROMPT = (
    "ஒரு பணியை எவ்வாறு நிறைவேற்ற வேண்டும் என்று கூறும் அறிவுரை கீழே உள்ளது. "
    "வேண்டுகோளைப் பொருத்தமாக நிறைவு செய்கின்ற பதில் ஒன்றை எழுதுக."
)

MAX_SAMPLES = 2500


def main():
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Parquet file not found at: {PARQUET_PATH}")

    table = pq.read_table(str(PARQUET_PATH), columns=["tam_Taml"])
    count = 0

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for tamil_turns in table["tam_Taml"].to_pylist():
            if not tamil_turns:
                continue
            for turn in tamil_turns:
                if len(turn) >= 2:
                    inst = turn[0].strip()
                    out = turn[1].strip()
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
                        if count >= MAX_SAMPLES:
                            break
            if count >= MAX_SAMPLES:
                break

    print(f"Done! Extracted {count} clean Tamil SFT entries to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

