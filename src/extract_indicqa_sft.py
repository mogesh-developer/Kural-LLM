"""
Extract clean Tamil Question-Answering pairs from IndicQA (indicqa.ta.json)
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = REPO_ROOT / "data" / "sft" / "indicqa.ta.json"
OUTPUT_FILE = REPO_ROOT / "data" / "sft" / "indicqa_tamil_sft.jsonl"

SYS_PROMPT = (
    "ஒரு பணியை எவ்வாறு நிறைவேற்ற வேண்டும் என்று கூறும் அறிவுரை கீழே உள்ளது. "
    "வேண்டுகோளைப் பொருத்தமாக நிறைவு செய்கின்ற பதில் ஒன்றை எழுதுக."
)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"IndicQA file not found at: {INPUT_FILE}")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for article in data.get("data", []):
            for paragraph in article.get("paragraphs", []):
                context = paragraph.get("context", "").strip()
                if not context:
                    continue

                for qa in paragraph.get("qas", []):
                    # Filter out unanswerable questions (SQuAD 2.0 'NO' category)
                    if qa.get("category") == "NO":
                        continue

                    answers = qa.get("answers", [])
                    if not answers:
                        continue

                    out = answers[0].get("text", "").strip()
                    inst = qa.get("question", "").strip()

                    # Ensure both question and answer are non-empty
                    if not inst or not out:
                        continue

                    entry = {
                        "instruction": inst,
                        "input": context,
                        "output": out,
                        "text": f"{SYS_PROMPT}\n\n### Instruction:\n{inst}\n\n### Input:\n{context}\n\n### Response:\n{out}\n",
                        "system_prompt": SYS_PROMPT,
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    count += 1

    print(f"Done! Extracted {count} clean Tamil QA pairs to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

