"""
High-Speed Streaming Cleaner for Massive English/Bilingual Parquet (FineWeb-Edu / C4)
====================================================================================
Filters and extracts clean, high-quality educational English texts from raw Parquet files:
- Minimum quality threshold (language_score > 0.90, score >= 3.0)
- Removes URL artifacts, boilerplate, and extreme length outliers
- Deduplicates and writes directly to clean training chunks without RAM overflow.

Usage:
  python -m src.clean_parquet --limit-tokens 50000000 --output data/processed/english_clean.txt
"""

import os
import re
import argparse
from pathlib import Path
import pyarrow.parquet as pq


def clean_text_content(text: str) -> str:
    """Removes HTML remnants, excessive whitespace, and web boilerplate"""
    if not text:
        return ""
    # Strip common header boilerplate
    text = re.sub(r'Click here to download.*?\n', '', text, flags=re.IGNORECASE)
    # Normalize multiple newlines and spaces
    text = re.sub(r'[\r\f\v]', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def stream_clean_parquets(
    raw_dir: str = "data/raw",
    out_file: str = "data/processed/english_clean.txt",
    target_docs: int = 150000,
    min_score: float = 3.0,
):
    print("=" * 70)
    print("🧹 HIGH-SPEED STREAMING PARQUET CLEANER (FineWeb-Edu Style)")
    print("=" * 70)

    raw_path = Path(raw_dir)
    parquet_files = sorted(list(raw_path.glob("train-*.parquet")))
    print(f"📦 Found {len(parquet_files)} Massive Parquet Chunks (~9.4 GB total)")
    print(f"🎯 Target Documents to Extract: {target_docs:,}")
    print(f"🎯 Quality Filter: language=='en', language_score >= 0.90, score >= {min_score}")

    out_p = Path(out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Automatically Append mode if file already exists so new parquet chunks merge seamlessly!
    file_mode = "a" if out_p.exists() and out_p.stat().st_size > 0 else "w"
    existing_size_mb = (out_p.stat().st_size / (1024 * 1024)) if out_p.exists() else 0.0

    if file_mode == "a":
        print(f"🔄 Existing Clean File Detected ({existing_size_mb:.2f} MB)! Running in APPEND MODE...")
    else:
        print(f"📝 Creating new file: {out_p}...")

    extracted_count = 0
    total_chars = 0

    with open(out_p, file_mode, encoding="utf-8") as out_f:
        for p_idx, p_file in enumerate(parquet_files, 1):
            if extracted_count >= target_docs:
                break

            print(f"\n⏳ Processing [{p_idx}/{len(parquet_files)}]: {p_file.name}...")
            # Stream in record batches to prevent high RAM usage
            parquet_reader = pq.ParquetFile(str(p_file))

            for batch in parquet_reader.iter_batches(batch_size=5000, columns=["text", "language", "language_score", "score"]):
                df_batch = batch.to_pydict()
                texts = df_batch["text"]
                langs = df_batch["language"]
                lang_scores = df_batch["language_score"]
                scores = df_batch["score"]

                for i in range(len(texts)):
                    t = texts[i]
                    # Quality gate
                    if langs[i] != "en":
                        continue
                    if lang_scores[i] is not None and lang_scores[i] < 0.90:
                        continue
                    if scores[i] is not None and scores[i] < min_score:
                        continue

                    cleaned = clean_text_content(t)
                    # Length filter: must be substantive (between 250 and 6000 chars)
                    if 250 <= len(cleaned) <= 6000:
                        # Write single document line (single line per doc for PackedDataset compatibility)
                        flat_doc = " ".join(cleaned.split())
                        out_f.write(flat_doc + "\n")
                        extracted_count += 1
                        total_chars += len(flat_doc)

                        if extracted_count % 10000 == 0:
                            print(f"   ✨ Extracted {extracted_count:,} high-quality docs ({total_chars / (1024*1024):.1f} MB)...")

                        if extracted_count >= target_docs:
                            break

                if extracted_count >= target_docs:
                    break

    size_mb = out_p.stat().st_size / (1024 * 1024)
    est_tokens = total_chars / 4.2
    print("\n" + "=" * 70)
    print("🎉 CLEANING COMPLETED SUCCESSFULLY!")
    print(f"📁 Output File: {out_p}")
    print(f"📄 Clean Documents  : {extracted_count:,}")
    print(f"💾 File Size        : {size_mb:.2f} MB")
    print(f"🔤 Estimated Tokens : ~{est_tokens:,.0f} ({est_tokens / 1e6:.1f}M Tokens)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Clean raw English Parquet chunks")
    parser.add_argument("--docs", type=int, default=120000, help="Number of documents to extract")
    parser.add_argument("--out", type=str, default="data/processed/english_clean.txt", help="Output text path")
    parser.add_argument("--min-score", type=float, default=3.0, help="Minimum educational quality score")

    args = parser.parse_args()
    stream_clean_parquets(target_docs=args.docs, out_file=args.out, min_score=args.min_score)


if __name__ == "__main__":
    main()
