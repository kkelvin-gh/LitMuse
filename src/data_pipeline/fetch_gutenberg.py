#!/usr/bin/env python3
"""
LitMuse - Project Gutenberg Fetcher & Cleaner (Fixed Import)
------------------------------------------------------------
Downloads public domain texts from Project Gutenberg,
cleans headers and footers, and saves them per author.
"""

import os
import re
import requests
from tqdm import tqdm
from bs4 import BeautifulSoup

# Optional: Try importing gutenberg_cleaner; fall back if unavailable
try:
    from gutenberg_cleaner import strip_headers  # works for some installs
except Exception:
    def strip_headers(text: str) -> str:
        """
        Minimal fallback for stripping Project Gutenberg headers and footers.
        Based on regex patterns of Gutenberg license text markers.
        """
        # remove everything before the START marker
        start_pattern = re.compile(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
        end_pattern = re.compile(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
        text = re.sub(r"\r\n", "\n", text)

        start_match = start_pattern.search(text)
        end_match = end_pattern.search(text)
        if start_match:
            text = text[start_match.end():]
        if end_match:
            text = text[:end_match.start()]

        return text.strip()


# ========== CONFIG ==========

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data/raw")
os.makedirs(DATA_DIR, exist_ok=True)

BOOKS = [
    {"author": "Fyodor Dostoevsky", "title": "Crime and Punishment", "gutenberg_id": 2554},
    {"author": "Franz Kafka", "title": "The Metamorphosis", "gutenberg_id": 5200},
    {"author": "Jane Austen", "title": "Pride and Prejudice", "gutenberg_id": 1342},
    {"author": "William Shakespeare", "title": "Hamlet", "gutenberg_id": 1524},
    {"author": "Edgar Allan Poe", "title": "The Raven", "gutenberg_id": 1065},
]


# ========== HELPERS ==========

def get_gutenberg_text_url(book_id: int) -> str:
    """
    Try to find a valid plain text or HTML URL for a Gutenberg ID.
    Includes fallback to cache/epub/ links (for older works like Dostoevsky).
    """
    possible_urls = [
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
        f"https://www.gutenberg.org/ebooks/{book_id}.txt.utf-8",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0-h.htm",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-h.htm",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",  # <-- new fallback
    ]
    for url in possible_urls:
        try:
            r = requests.head(url, timeout=5)
            if r.status_code == 200:
                return url
        except requests.RequestException:
            continue
    raise ValueError(f"No valid text or HTML URL found for book {book_id}")


def fetch_book(book_meta: dict) -> str:
    """
    Download the raw text (or HTML) from Project Gutenberg.
    """
    book_id = book_meta["gutenberg_id"]
    url = get_gutenberg_text_url(book_id)
    print(f"📘 Downloading '{book_meta['title']}' from {url}")
    response = requests.get(url, timeout=15)
    response.raise_for_status()

    if url.endswith(".htm") or url.endswith(".html"):
        # Extract visible text from HTML version
        soup = BeautifulSoup(response.text, "html.parser")
        text = soup.get_text(separator="\n")
        return text
    return response.text


def clean_gutenberg_text(raw_text: str) -> str:
    cleaned = strip_headers(raw_text)
    cleaned = re.sub(r'\r\n', '\n', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


def save_clean_text(author: str, title: str, text: str):
    safe_author = re.sub(r'[^a-zA-Z0-9_]+', '_', author.lower())
    safe_title = re.sub(r'[^a-zA-Z0-9_]+', '_', title.lower())
    author_dir = os.path.join(DATA_DIR, safe_author)
    os.makedirs(author_dir, exist_ok=True)

    filepath = os.path.join(author_dir, f"{safe_title}.txt")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"✅ Saved: {filepath}")


# ========== MAIN ==========

def main():
    print("📚 Starting Project Gutenberg download for LitMuse dataset...")
    for book in tqdm(BOOKS):
        try:
            raw = fetch_book(book)
            cleaned = clean_gutenberg_text(raw)
            save_clean_text(book["author"], book["title"], cleaned)
        except Exception as e:
            print(f"⚠️ Error processing {book['title']}: {e}")
    print("🎉 Done! All texts saved to data/raw/")


if __name__ == "__main__":
    main()
