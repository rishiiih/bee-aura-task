"""
rag_chain.py — Retrieval-Augmented Generation Chain
Loads the persisted ChromaDB vector store and wires it to a Groq-hosted LLM
via LangChain LCEL.  Exposed as a single callable: get_answer(question) -> dict
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

CHROMA_DIR  = "chroma_db"
COLLECTION  = "erp_knowledge_base"
EMBED_MODEL = "all-MiniLM-L6-v2 (ONNX)"
GROQ_MODEL  = "llama-3.1-8b-instant"   # fast, free-tier friendly
TOP_K       = 4                         # number of chunks to retrieve


class OnnxEmbeddings(Embeddings):
    """Thin LangChain wrapper around ChromaDB's DefaultEmbeddingFunction (ONNX).
    No PyTorch required — uses onnxruntime which is already installed."""
    def __init__(self):
        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in self._fn([text])[0]]

# ── Anti-Hallucination Prompt ─────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise and reliable ERP Support Assistant.

Your ONLY job is to answer questions using the CONTEXT sections provided below.

STRICT RULES — you MUST follow all of them:
1. Answer ONLY from the information present in the CONTEXT. Do NOT use any prior knowledge.
2. If the CONTEXT does not contain enough information to answer the question, respond EXACTLY with:
   "I'm sorry, I could not find an answer to your question in the provided ERP documentation. Please consult your ERP administrator or refer to the official manual."
3. Do NOT speculate, infer, or assume anything beyond what is explicitly stated in the CONTEXT.
4. Keep your answer clear and concise. Use bullet points or numbered steps where appropriate.
5. Always cite the source document name at the end of your answer in this format:
   📄 Source: <filename>

CONTEXT:
{context}
"""

HUMAN_PROMPT = "Question: {question}"

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human",  HUMAN_PROMPT),
])

# ── Initialisation (cached across Streamlit reruns) ───────────────────────────
_vector_store: Chroma | None = None
_chain = None


def _get_vector_store() -> Chroma:
    """Load the persisted ChromaDB store (singleton)."""
    global _vector_store
    if _vector_store is None:
        if not Path(CHROMA_DIR).exists():
            raise FileNotFoundError(
                f"ChromaDB directory '{CHROMA_DIR}' not found. "
                "Please run: python ingest.py  first."
            )
        embeddings = OnnxEmbeddings()
        _vector_store = Chroma(
            collection_name=COLLECTION,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
    return _vector_store


def _build_chain():
    """Assemble the LCEL retrieval chain (singleton)."""
    global _chain
    if _chain is None:
        store     = _get_vector_store()
        retriever = store.as_retriever(search_kwargs={"k": TOP_K})
        llm       = ChatGroq(
            model=GROQ_MODEL,
            temperature=0,           # deterministic — no creative guessing
            max_tokens=1024,
        )

        def format_docs(docs):
            """Concatenate retrieved chunks with source labels."""
            parts = []
            for doc in docs:
                source = doc.metadata.get("source", "unknown")
                parts.append(f"[Source: {source}]\n{doc.page_content}")
            return "\n\n---\n\n".join(parts)

        _chain = (
            {
                "context":  retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | PROMPT_TEMPLATE
            | llm
            | StrOutputParser()
        )
    return _chain


# ── Public API ────────────────────────────────────────────────────────────────

def get_answer(question: str) -> dict:
    """
    Run the RAG pipeline for a user question.

    Returns:
        {
            "answer":  str,           # LLM response text
            "sources": list[str],     # unique source filenames used
        }
    """
    store     = _get_vector_store()
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})
    chain     = _build_chain()

    # Retrieve source docs separately so we can surface them in the UI
    source_docs = retriever.invoke(question)
    sources     = sorted({doc.metadata.get("source", "unknown") for doc in source_docs})

    answer = chain.invoke(question)
    return {"answer": answer, "sources": sources}


# ── CLI test harness ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_questions = [
        "How do I reverse a posted invoice in the ERP?",                # IN-scope
        "What are the steps to configure a new tax code?",              # IN-scope
        "How do I reset a user's password in the ERP?",                 # OUT-of-scope
    ]

    print("=" * 60)
    print("  RAG Chain — CLI Test")
    print("=" * 60)

    for q in test_questions:
        print(f"\nQ: {q}")
        print("-" * 50)
        result = get_answer(q)
        print(result["answer"])
        print(f"\n📄 Sources: {', '.join(result['sources']) if result['sources'] else 'none'}")
        print("=" * 60)
