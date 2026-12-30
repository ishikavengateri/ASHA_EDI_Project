"""
build_database.py
Builds the permanent search database for the ASHA assistant:

    PDFs in data/  ->  text  ->  overlapping chunks  ->  embeddings  ->  ChromaDB

Run it once, and again whenever you add or change a PDF in the data folder.
It replaces the old handbook collection, so chunks are never stored twice.

How to run (in Terminal, inside the ASHA_EDI_FY_Project folder):
    source venv/bin/activate
    python build_database.py
"""

import sys
import time

import chromadb
import pymupdf

# Reuse the PDF reading, chunking and embedding code we already tested.
from test_pdf_chromadb import (
    BATCH_SIZE, DATA_FOLDER, check_embedding_model, embed, extract_pages, make_chunks,
)

DB_FOLDER = "chroma_db"              # permanent database folder (ignored by Git)
COLLECTION_NAME = "asha_handbooks"
# Best setting measured by tune_chunks.py: the answer was in the top 3 results
# for 10 out of 10 test questions (1500/300 got 8 out of 10).
CHUNK_SIZE = 1000
OVERLAP = 200


def add_printed_pages(chunks, pdf_path):
    """
    Save the page number PRINTED in the handbook with each chunk. It differs from
    the PDF's own count because of the cover and contents pages (PDF page 64 is
    printed page 52), and ASHAs will check answers against the printed book.
    """
    with pymupdf.open(pdf_path) as doc:
        for chunk in chunks:
            meta = chunk["metadata"]
            for key in ("page_start", "page_end"):
                label = doc[meta[key] - 1].get_label()
                meta[key.replace("page", "printed")] = label or str(meta[key])


def main():
    check_embedding_model()

    # 2) Read every PDF and cut it into chunks
    print(f"\n2) Reading PDFs from '{DATA_FOLDER}' (chunk size {CHUNK_SIZE}, overlap {OVERLAP})...")
    chunks = []
    for pdf_path in sorted(DATA_FOLDER.glob("*.pdf")):
        pages, _ = extract_pages(pdf_path)
        if not pages:
            print(f"   {pdf_path.name}: no text found (may be a scanned PDF). Skipping.")
            continue
        pdf_chunks = make_chunks(pages, pdf_path.name, CHUNK_SIZE, OVERLAP)
        add_printed_pages(pdf_chunks, pdf_path)
        chunks.extend(pdf_chunks)
        print(f"   {pdf_path.name}: {len(pages)} pages -> {len(pdf_chunks)} chunks")
    if not chunks:
        print("   No text found. Put at least one PDF in the data folder and try again.")
        sys.exit(1)

    # 3) Embed everything BEFORE touching the old database, so that if this
    #    step fails, the old database still works.
    print(f"\n3) Making embeddings for {len(chunks)} chunks...")
    start = time.time()
    embeddings = []
    for i in range(0, len(chunks), BATCH_SIZE):
        embeddings.extend(embed([c["text"] for c in chunks[i:i + BATCH_SIZE]], "document"))
    print(f"   OK - {time.time() - start:.1f} seconds")

    # 4) Replace the old collection with the new one
    print(f"\n4) Saving to '{DB_FOLDER}'...")
    client = chromadb.PersistentClient(path=DB_FOLDER)
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},   # 0 = same meaning, bigger = less similar
    )
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i:i + BATCH_SIZE],
            metadatas=[c["metadata"] for c in batch],
        )
    print(f"   OK - {collection.count()} chunks saved")
    print('\nDatabase ready. Now try:  python ask.py "For how many days should zinc be given?"')


if __name__ == "__main__":
    main()
