"""
PDF AI Agent — Ollama Edition
100% local, 100% free, 100% Python

Pipeline:
  PDF → PyMuPDF renders pages as PNG images
      → Ollama vision model extracts text (OCR + layout)
      → ChromaDB stores embeddings for fast retrieval
      → Ollama LLM answers questions with RAG
"""

import os
import base64
import json
import re
import tempfile
from pathlib import Path
from typing import Optional

import fitz                          # PyMuPDF
import ollama                        # Ollama Python client
import chromadb                      # Local vector DB
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from sentence_transformers import SentenceTransformer  # fallback embedder


# ── Config ─────────────────────────────────────────────────────────────────────
VISION_MODEL   = "llama3.2-vision"   # For image/OCR extraction
TEXT_MODEL     = "llama3.2"          # For Q&A (faster, no vision needed)
EMBED_MODEL    = "nomic-embed-text"  # Ollama embedding model
DPI            = 150                 # Page render resolution
CHUNK_SIZE     = 800                 # Characters per RAG chunk
CHUNK_OVERLAP  = 100
MAX_PAGES      = 30
TOP_K          = 4                   # Chunks to retrieve per query


# ── Helpers ────────────────────────────────────────────────────────────────────
def check_ollama_models() -> dict:
    """Check which required models are available locally."""
    try:
        available = {m["name"].split(":")[0] for m in ollama.list()["models"]}
    except Exception:
        available = set()

    return {
        "vision":  VISION_MODEL.split(":")[0] in available,
        "text":    TEXT_MODEL.split(":")[0] in available,
        "embed":   EMBED_MODEL.split(":")[0] in available,
        "available": available,
    }


def image_to_base64(png_bytes: bytes) -> str:
    return base64.standard_b64encode(png_bytes).decode("utf-8")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks for RAG."""
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]


# ── Step 1: Render PDF pages to images ────────────────────────────────────────
def render_pdf_pages(pdf_path: str, dpi: int = DPI) -> list[dict]:
    """Render each PDF page to a PNG image (bytes + metadata)."""
    doc = fitz.open(pdf_path)
    pages = []
    total = min(len(doc), MAX_PAGES)
    zoom = dpi / 72

    for i in range(total):
        page = doc[i]
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        pages.append({
            "page_num":    i + 1,
            "png_bytes":   pix.tobytes("png"),
            "width":       pix.width,
            "height":      pix.height,
            "text_native": page.get_text().strip(),  # native text (may be empty for scanned)
        })

    doc.close()
    return pages


# ── Step 2: Extract text via Ollama Vision ────────────────────────────────────
def extract_page_text(page: dict, use_vision: bool = True) -> str:
    """
    Extract text from a page image using Ollama vision model.
    Falls back to native PDF text if vision model unavailable.
    """
    # If native text is rich enough, use it directly (faster)
    if not use_vision and len(page["text_native"]) > 50:
        return page["text_native"]

    prompt = """Extract ALL text from this document page exactly as it appears.
- Preserve numbers, dates, and formatting
- Reproduce tables in plain text with | separators
- For charts/diagrams write: [FIGURE: brief description]
- Output ONLY the extracted content, nothing else."""

    try:
        b64 = image_to_base64(page["png_bytes"])
        response = ollama.chat(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [b64],
            }]
        )
        return response["message"]["content"].strip()

    except Exception as e:
        # Fallback: use native PDF text extraction
        print(f"  ⚠️  Vision model error on page {page['page_num']}: {e}")
        return page["text_native"] or f"[Page {page['page_num']}: extraction failed]"


# ── Step 3: Build ChromaDB vector store ───────────────────────────────────────
def build_vector_store(extracted_pages: list[dict]) -> chromadb.Collection:
    """
    Chunk all extracted text and store in a local ChromaDB collection
    with Ollama embeddings (or sentence-transformers fallback).
    """
    client = chromadb.Client()  # in-memory, no disk needed

    # Try Ollama embeddings first, fall back to sentence-transformers
    try:
        ef = OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name=EMBED_MODEL,
        )
        collection = client.create_collection("pdf_chunks", embedding_function=ef)
        use_ollama_embed = True
    except Exception:
        collection = client.create_collection("pdf_chunks")
        use_ollama_embed = False

    docs, ids, metas = [], [], []
    chunk_id = 0

    for p in extracted_pages:
        chunks = chunk_text(p["extracted_text"])
        for chunk in chunks:
            docs.append(chunk)
            ids.append(f"chunk_{chunk_id}")
            metas.append({"page_num": p["page_num"]})
            chunk_id += 1

    if not use_ollama_embed:
        # Use sentence-transformers for embeddings
        st_model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = st_model.encode(docs).tolist()
        collection.add(documents=docs, embeddings=embeddings, ids=ids, metadatas=metas)
    else:
        collection.add(documents=docs, ids=ids, metadatas=metas)

    return collection


# ── Step 4: RAG retrieval ─────────────────────────────────────────────────────
def retrieve_context(query: str, collection: chromadb.Collection, k: int = TOP_K) -> str:
    """Retrieve the most relevant chunks for a query."""
    results = collection.query(query_texts=[query], n_results=min(k, collection.count()))
    
    parts = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        parts.append(f"[Page {meta['page_num']}]\n{doc}")
    return "\n\n---\n\n".join(parts)


# ── Step 5: Answer questions ───────────────────────────────────────────────────
def answer_question(
    question: str,
    collection: chromadb.Collection,
    conversation_history: list[dict],
    full_context: str,
    use_rag: bool = True,
) -> str:
    """
    Answer using RAG (retrieves relevant chunks) or full context.
    Maintains conversation history for multi-turn Q&A.
    """
    if use_rag and collection.count() > 0:
        context = retrieve_context(question, collection)
    else:
        context = full_context[:6000]  # truncate for context window

    system = f"""You are an intelligent document assistant with access to extracted PDF content.

RELEVANT DOCUMENT SECTIONS:
{context}

Rules:
- Answer based ONLY on the document content above
- Always cite page numbers: "According to page X..."
- If the answer isn't in the document, say so clearly
- Be concise but complete"""

    messages = []
    # Add last 6 turns of history
    for h in conversation_history[-6:]:
        messages.append(h)
    messages.append({"role": "user", "content": question})

    response = ollama.chat(
        model=TEXT_MODEL,
        messages=[{"role": "system", "content": system}] + messages,
    )
    return response["message"]["content"].strip()


# ── Step 6: Summarize document ────────────────────────────────────────────────
def summarize_document(full_context: str) -> dict:
    """Generate structured document summary using Ollama."""
    snippet = full_context[:4000]

    prompt = f"""Analyze this document and return ONLY a JSON object (no markdown, no explanation):
{{
  "title": "document title or best guess",
  "document_type": "type (report/invoice/contract/manual/etc)",
  "language": "primary language",
  "key_topics": ["topic1", "topic2", "topic3"],
  "summary": "2-3 sentence summary",
  "key_findings": ["finding1", "finding2", "finding3"],
  "has_tables": true or false,
  "has_figures": true or false
}}

DOCUMENT:
{snippet}"""

    response = ollama.chat(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response["message"]["content"].strip()

    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "title": "Document",
            "document_type": "Unknown",
            "language": "Unknown",
            "key_topics": [],
            "summary": text[:300],
            "key_findings": [],
            "has_tables": False,
            "has_figures": False,
        }


# ── Main Agent Class ───────────────────────────────────────────────────────────
class PDFAgent:
    """
    Local PDF AI Agent — Ollama + ChromaDB + sentence-transformers.
    Zero API keys. Fully offline.

    Usage:
        agent = PDFAgent()
        summary = agent.load_pdf("document.pdf")
        answer  = agent.chat("What are the main findings?")
    """

    def __init__(self):
        self.pages: list[dict] = []
        self.extracted_pages: list[dict] = []
        self.full_context: str = ""
        self.collection: Optional[chromadb.Collection] = None
        self.summary: Optional[dict] = None
        self.conversation_history: list[dict] = []
        self._status_callback = None   # optional progress hook for Gradio

    def set_status_callback(self, fn):
        """Register a callback fn(message: str) for progress updates."""
        self._status_callback = fn

    def _status(self, msg: str):
        print(msg)
        if self._status_callback:
            self._status_callback(msg)

    def load_pdf(self, pdf_path: str, use_vision: bool = True) -> dict:
        """Full pipeline: render → extract → embed → summarize."""
        self.conversation_history = []
        self._status(f"📄 Loading: {Path(pdf_path).name}")

        # 1. Render
        self._status("📸 Rendering pages...")
        self.pages = render_pdf_pages(pdf_path)
        self._status(f"   ✅ {len(self.pages)} page(s) rendered")

        # 2. Extract text
        self._status(f"🔍 Extracting text {'(vision model)' if use_vision else '(native)'}...")
        self.extracted_pages = []
        for p in self.pages:
            self._status(f"   Page {p['page_num']}/{len(self.pages)}...")
            text = extract_page_text(p, use_vision=use_vision)
            self.extracted_pages.append({**p, "extracted_text": text})

        # 3. Build context
        self.full_context = "\n\n".join(
            f"--- PAGE {p['page_num']} ---\n{p['extracted_text']}"
            for p in self.extracted_pages
        )
        self._status(f"   ✅ {len(self.full_context):,} characters extracted")

        # 4. Vector store
        self._status("🗄️  Building vector store...")
        self.collection = build_vector_store(self.extracted_pages)
        self._status(f"   ✅ {self.collection.count()} chunks indexed")

        # 5. Summarize
        self._status("📊 Generating summary...")
        self.summary = summarize_document(self.full_context)
        self._status("✅ Ready!")

        return self.summary

    def chat(self, question: str) -> str:
        if not self.full_context:
            return "❌ No document loaded. Please upload a PDF first."

        answer = answer_question(
            question=question,
            collection=self.collection,
            conversation_history=self.conversation_history,
            full_context=self.full_context,
        )

        self.conversation_history.append({"role": "user",      "content": question})
        self.conversation_history.append({"role": "assistant", "content": answer})

        return answer

    def reset_chat(self):
        self.conversation_history = []

    @property
    def page_count(self) -> int:
        return len(self.pages)


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Check models
    status = check_ollama_models()
    if not status["vision"]:
        print(f"⚠️  Vision model '{VISION_MODEL}' not found. Run: ollama pull {VISION_MODEL}")
    if not status["text"]:
        print(f"⚠️  Text model '{TEXT_MODEL}' not found. Run: ollama pull {TEXT_MODEL}")

    if len(sys.argv) < 2:
        print("Usage: python pdf_agent.py <path_to_pdf>")
        sys.exit(1)

    agent = PDFAgent()
    summary = agent.load_pdf(sys.argv[1])

    print(f"\n📋 {summary.get('title')}")
    print(f"   {summary.get('summary')}\n")

    while True:
        q = input("You: ").strip()
        if not q or q.lower() in ("quit", "exit"):
            break
        if q.lower() == "reset":
            agent.reset_chat()
            print("✅ Conversation cleared.")
            continue
        print(f"\n🤖 {agent.chat(q)}\n")
