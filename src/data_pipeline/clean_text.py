"""
clean_text.py
------------------
Preprocess raw Gutenberg texts into a clean, structured dataset for LitMuse.
Each record = {"author": "<author_name>", "text": "<cleaned paragraph or sentence>"}

Output:
    data/processed/litmuse_dataset.jsonl
"""

import os
import json
import re
import random
from pathlib import Path
from tqdm import tqdm
import nltk

# ---------------------------------------------------------------------
# ✅ Ensure NLTK tokenizers are available
# ---------------------------------------------------------------------
for resource in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# ---------------------------------------------------------------------
# 📂 Directory setup
# ---------------------------------------------------------------------
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = PROCESSED_DIR / "litmuse_dataset.jsonl"


# ---------------------------------------------------------------------
# 🧹 Text Cleaning
# ---------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Basic cleaning: remove Gutenberg artifacts, footnotes, and normalize spacing."""
    # Remove Gutenberg headers/footers
    text = re.sub(r"\*\*\* START OF.*?\*\*\*", "", text, flags=re.DOTALL)
    text = re.sub(r"\*\*\* END OF.*?\*\*\*", "", text, flags=re.DOTALL)

    # Remove underscores (e.g., _italicized words_)
    text = re.sub(r"_([^_]+)_", r"\1", text)

    # Remove bracketed or angled text (stage directions, HTML, etc.)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\<.*?\>", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------
# ✂️ Chunking into smaller segments
# ---------------------------------------------------------------------
def chunk_text(text: str, min_len: int = 50, max_len: int = 200) -> list[str]:
    """
    Split text into manageable-length chunks suitable for model training.
    """
    sentences = nltk.sent_tokenize(text)
    chunks = []
    buffer = ""

    for sent in sentences:
        if len(buffer.split()) + len(sent.split()) < max_len:
            buffer += " " + sent
        else:
            if buffer.strip():
                chunks.append(buffer.strip())
            buffer = sent

    if buffer.strip():
        chunks.append(buffer.strip())

    # Filter out very short fragments
    return [c for c in chunks if len(c.split()) >= min_len]


# ---------------------------------------------------------------------
# 🧠 Process author directory
# ---------------------------------------------------------------------
def process_author(author_dir: Path, author_name: str) -> list[dict]:
    """Read and clean all text files for a given author."""
    records = []
    for file in author_dir.glob("*.txt"):
        try:
            with open(file, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            cleaned = clean_text(raw_text)
            chunks = chunk_text(cleaned)
            for c in chunks:
                records.append({"author": author_name, "text": c})
        except Exception as e:
            print(f"⚠️ Error processing {file.name}: {e}")
    return records


# ---------------------------------------------------------------------
# 🚀 Main pipeline
# ---------------------------------------------------------------------
def main():
    print("🧹 Starting text cleaning and dataset assembly for LitMuse...")

    if not any(RAW_DATA_DIR.glob("*")):
        print(f"⚠️ No author folders found in {RAW_DATA_DIR}. Did you run fetch_gutenberg.py?")
        return

    all_records = []

    for author_dir in tqdm(list(RAW_DATA_DIR.glob("*")), desc="Processing authors"):
        if not author_dir.is_dir():
            continue
        author_name = author_dir.name.replace("_", " ").title()
        author_records = process_author(author_dir, author_name)
        print(f"✅ {author_name}: {len(author_records)} cleaned text samples.")
        all_records.extend(author_records)

    # Optional: Shuffle for dataset variety
    random.shuffle(all_records)

    # Save JSONL
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for record in all_records:
            json.dump(record, out_f, ensure_ascii=False)
            out_f.write("\n")

    print(f"\n🎉 Done! Saved {len(all_records):,} cleaned samples to {OUTPUT_FILE}")


# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()
