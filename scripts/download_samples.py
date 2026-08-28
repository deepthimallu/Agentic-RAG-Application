#!/usr/bin/env python3
"""
Download sample PDF documents for testing the Agentic RAG system.
Run this script once to populate the data/uploads directory.
"""

import os
import urllib.request
from pathlib import Path

# Sample open-source PDFs for testing
SAMPLE_DOCS = [
    {
        "url": "https://arxiv.org/pdf/2005.11401",
        "filename": "rag_original_paper.pdf",
        "description": "Original RAG paper by Lewis et al. (2020)",
    },
    {
        "url": "https://arxiv.org/pdf/2312.10997",
        "filename": "rag_survey_2024.pdf",
        "description": "Retrieval-Augmented Generation survey (2024)",
    },
]

def download_samples():
    data_dir = Path(__file__).parent.parent / "data" / "uploads"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading sample documents for testing...\n")
    for doc in SAMPLE_DOCS:
        filepath = data_dir / doc["filename"]
        if filepath.exists():
            print(f"  ✓ Already exists: {doc['filename']}")
            continue
        print(f"  ↓ Downloading: {doc['filename']} ({doc['description']})")
        try:
            urllib.request.urlretrieve(doc["url"], filepath)
            print(f"  ✓ Saved to: {filepath}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print(f"\nDone! Files are in: {data_dir}")
    print("\nNext: Run the following to ingest them:")
    for doc in SAMPLE_DOCS:
        print(f"  curl -X POST http://localhost:8000/api/ingest -F 'file=@data/uploads/{doc[\"filename\"]}'")


if __name__ == "__main__":
    download_samples()
