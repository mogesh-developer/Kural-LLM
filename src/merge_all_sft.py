"""
Master Tamil SFT Dataset Merger & Deduplicator
=============================================
Merges all extracted Tamil SFT datasets:
1. Tamil Alpaca (51.8k)
2. Aya Tamil (8.6k)
3. Vazhi Tamil (4.0k)
4. Dolly Tamil (2.5k)
5. Tamil Culture & Literature (1.5k)
6. IndicQA Tamil (1.2k)
7. Tamil Med Clinical (0.5k)

Outputs both .jsonl and .parquet formats ready for Kural-Chat SFT training.
"""

import json
import random
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
SFT_DIR = REPO_ROOT / "data" / "sft"

OUTPUT_JSONL = SFT_DIR / "master_tamil_sft.jsonl"
OUTPUT_PARQUET = SFT_DIR / "master_tamil_sft.parquet"

SYS_PROMPT_DEFAULT = (
    "ஒரு பணியை எவ்வாறு நிறைவேற்ற வேண்டும் என்று கூறும் அறிவுரை கீழே உள்ளது. "
    "வேண்டுகோளைப் பொருத்தமாக நிறைவு செய்கின்ற பதில் ஒன்றை எழுதுக."
)


def load_parquet_alpaca(path):
    rows = []
    if not path.exists():
        print(f"⚠️ Warning: Alpaca parquet not found at {path}")
        return rows
    table = pq.read_table(str(path))
    for i in range(table.num_rows):
        inst = table["instruction"][i].as_py()
        inp = table["input"][i].as_py() if "input" in table.column_names else ""
        out = table["output"][i].as_py()
        rows.append({
            "instruction": inst,
            "input": inp or "",
            "output": out,
            "source": "tamil_alpaca",
        })
    return rows


def load_jsonl(path, source_name):
    rows = []
    if not path.exists():
        print(f"⚠️ Warning: {path.name} not found")
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                inst = data.get("instruction", "")
                inp = data.get("input", "")
                out = data.get("output", "")
                rows.append({
                    "instruction": inst,
                    "input": inp or "",
                    "output": out,
                    "source": source_name,
                })
            except Exception:
                continue
    return rows


def main():
    print("=" * 65)
    print("🔄 MERGING ALL TAMIL SFT DATASETS...")
    print("=" * 65)

    all_sources = [
        ("Tamil Alpaca", SFT_DIR / "train-00000-of-00001-e96a6e4e7f400cce.parquet", "parquet"),
        ("Aya Tamil", SFT_DIR / "aya_tamil_sft.jsonl", "jsonl"),
        ("Vazhi Tamil", SFT_DIR / "vazhi_tamil_sft.jsonl", "jsonl"),
        ("Dolly Tamil", SFT_DIR / "dolly_tamil_sft.jsonl", "jsonl"),
        ("Tamil Culture & GK", SFT_DIR / "tamil_culture_sft.jsonl", "jsonl"),
        ("IndicQA Tamil", SFT_DIR / "indicqa_tamil_sft.jsonl", "jsonl"),
        ("Tamil Med Clinical", SFT_DIR / "tamil_med_sft.jsonl", "jsonl"),
        ("Tamil QA Pairs", SFT_DIR / "tamil_qa_pairs_sft.jsonl", "jsonl"),
        ("TamilQA", SFT_DIR / "tamilqa_sft.jsonl", "jsonl"),
        ("Chaii Tamil", SFT_DIR / "chaii_tamil_sft.jsonl", "jsonl"),
    ]

    merged = []
    counts_by_source = {}

    for name, path, kind in all_sources:
        if kind == "parquet":
            records = load_parquet_alpaca(path)
        else:
            records = load_jsonl(path, name.lower().replace(" ", "_"))

        counts_by_source[name] = len(records)
        print(f"  • {name:<22}: {len(records):>6,} raw samples")
        merged.extend(records)

    print("-" * 65)
    print(f"Total Raw Collected   : {len(merged):,}")

    # Deduplicate and Clean
    seen = set()
    cleaned = []
    duplicates = 0
    skipped_empty = 0

    for r in merged:
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()

        if not inst or not out:
            skipped_empty += 1
            continue

        # Dedup key by normalized instruction and input
        key = (inst.lower(), inp.lower())
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)

        cleaned.append({
            "instruction": inst,
            "input": inp,
            "output": out,
            "source": r.get("source", "sft"),
        })

    print(f"Skipped Empty/Invalid : {skipped_empty:,}")
    print(f"Deduplicated Dups     : {duplicates:,}")
    print(f"Final Clean Samples   : {len(cleaned):,}")
    print("=" * 65)

    # Deterministic Shuffle
    random.seed(42)
    random.shuffle(cleaned)

    # 1. Save JSONL
    print(f"💾 Saving to JSONL: {OUTPUT_JSONL.name} ...")
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. Save Parquet
    print(f"💾 Saving to Parquet: {OUTPUT_PARQUET.name} ...")
    table = pa.Table.from_pydict({
        "instruction": [r["instruction"] for r in cleaned],
        "input": [r["input"] for r in cleaned],
        "output": [r["output"] for r in cleaned],
        "source": [r["source"] for r in cleaned],
    })
    pq.write_table(table, str(OUTPUT_PARQUET), compression="snappy")

    print("\n✅ MASTER MERGE COMPLETE!")
    print(f"   JSONL  : {OUTPUT_JSONL} ({OUTPUT_JSONL.stat().st_size / (1024*1024):.2f} MB)")
    print(f"   Parquet: {OUTPUT_PARQUET} ({OUTPUT_PARQUET.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()

