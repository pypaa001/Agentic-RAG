"""
indexer.py — Build a FAISS vector store from PDF files.

Usage:
    python indexer.py --pdf_dir ./papers --index_dir ./faiss_index
"""

import argparse
import os
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text page-by-page from a PDF, preserving page numbers."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "source": Path(pdf_path).name, "page": i})
    return pages


def main():
    parser = argparse.ArgumentParser(description="Index PDFs into a FAISS vector store.")
    parser.add_argument("--pdf_dir", default="./papers", help="Folder containing PDF files")
    parser.add_argument("--index_dir", default="./faiss_index", help="Where to save the FAISS index")
    args = parser.parse_args()

    pdf_files = list(Path(args.pdf_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{args.pdf_dir}'. Exiting.")
        return

    print(f"Found {len(pdf_files)} PDF(s): {[f.name for f in pdf_files]}")

    # Extract text from all PDFs
    all_pages = []
    for pdf_path in pdf_files:
        pages = extract_text_from_pdf(str(pdf_path))
        all_pages.extend(pages)
        print(f"  Extracted {len(pages)} pages from {pdf_path.name}")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    docs = []
    for page in all_pages:
        chunks = splitter.create_documents(
            texts=[page["text"]],
            metadatas=[{"source": page["source"], "page": page["page"]}],
        )
        docs.extend(chunks)
    print(f"Created {len(docs)} chunks total.")

    # Embed with sentence-transformers
    print("Loading embedding model (sentence-transformers/all-mpnet-base-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    # Build and save FAISS index
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(args.index_dir)
    print(f"Index saved to '{args.index_dir}'.")


if __name__ == "__main__":
    main()