"""
ingest.py - ERP Knowledge Base Ingestion Pipeline
Loads all TXT/PDF files from the docs/ folder, splits them into chunks,
embeds them with a local HuggingFace model, and persists to ChromaDB.

Run once (or whenever docs change):
    .venv/Scripts/python ingest.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

DOCS_DIR      = Path("docs")
CHROMA_DIR    = "chroma_db"
EMBED_MODEL   = "all-MiniLM-L6-v2 (ONNX via chromadb)"
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50
COLLECTION    = "erp_knowledge_base"


class OnnxEmbeddings(Embeddings):
    """Thin LangChain wrapper around ChromaDB's DefaultEmbeddingFunction (ONNX).
    No PyTorch required — uses onnxruntime which is already installed."""
    def __init__(self):
        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in self._fn([text])[0]]

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_documents(docs_dir: Path) -> list:
    """Load all .txt and .pdf files from docs_dir with source metadata."""
    docs = []
    supported = {".txt": TextLoader, ".pdf": PyPDFLoader}

    for file_path in sorted(docs_dir.iterdir()):
        suffix = file_path.suffix.lower()
        if suffix not in supported:
            continue
        loader_cls = supported[suffix]
        print(f"  Loading: {file_path.name}")
        try:
            loader = loader_cls(str(file_path), encoding="utf-8") if suffix == ".txt" \
                     else loader_cls(str(file_path))
            file_docs = loader.load()
            # Attach source filename to every page's metadata
            for doc in file_docs:
                doc.metadata["source"] = file_path.name
            docs.extend(file_docs)
        except Exception as exc:
            print(f"  [WARN] Could not load {file_path.name}: {exc}")

    return docs


def split_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    return chunks


def build_vector_store(chunks: list) -> Chroma:
    """Embed chunks and persist them in ChromaDB."""
    print(f"\n  Initialising embedding model: {EMBED_MODEL}")
    print("  (First run downloads ~80 MB — subsequent runs are instant)\n")

    embeddings = OnnxEmbeddings()

    # Wipe the existing collection so re-runs don't duplicate chunks
    vector_store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    # Clear old data before re-ingesting
    existing = vector_store.get()
    if existing["ids"]:
        vector_store.delete(ids=existing["ids"])
        print(f"  Cleared {len(existing['ids'])} existing chunks from ChromaDB.\n")

    # Add fresh chunks
    vector_store.add_documents(chunks)
    return vector_store


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ERP Knowledge Base — Ingestion Pipeline")
    print("=" * 60)

    if not DOCS_DIR.exists() or not any(DOCS_DIR.iterdir()):
        print(f"\n[ERROR] No documents found in '{DOCS_DIR}/'.")
        print("  Add .txt or .pdf ERP manuals then re-run this script.")
        sys.exit(1)

    # Step 1: Load
    print("\n[1/3] Loading documents...")
    docs = load_documents(DOCS_DIR)
    print(f"  → {len(docs)} document(s) loaded.")

    # Step 2: Split
    print("\n[2/3] Splitting into chunks...")
    chunks = split_documents(docs)
    print(f"  → {len(chunks)} chunks created  "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Summarise chunks per source
    from collections import Counter
    source_counts = Counter(c.metadata.get("source", "unknown") for c in chunks)
    for src, cnt in sorted(source_counts.items()):
        print(f"     • {src}: {cnt} chunks")

    # Step 3: Embed & store
    print("\n[3/3] Embedding and storing in ChromaDB...")
    store = build_vector_store(chunks)
    print(f"  → ChromaDB persisted to '{CHROMA_DIR}/'")

    # Smoke test
    print("\n[SMOKE TEST] Running a sample similarity search...")
    results = store.similarity_search("How do I reverse an invoice?", k=3)
    print(f"  → Retrieved {len(results)} chunks for: 'How do I reverse an invoice?'")
    for i, r in enumerate(results, 1):
        preview = r.page_content[:120].replace("\n", " ")
        print(f"     [{i}] ({r.metadata.get('source', '?')}) {preview}...")

    print("\n" + "=" * 60)
    print("  Ingestion complete! You can now run: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
