# 🤖 PDF Intelligence Agent — Ollama Edition

**100% local · 100% free · 100% Python · Zero API keys**

## Architecture

```
PDF file
  │
  ▼
[PyMuPDF]          Render each page → PNG image
  │
  ▼
[Ollama Vision]    llama3.2-vision reads images → extracts text + OCR
  │
  ▼
[ChromaDB]         Chunks text → stores embeddings locally
  │
  ▼
[Ollama LLM]       RAG: retrieve relevant chunks → llama3.2 answers questions
  │
  ▼
[Gradio UI]        Browser interface at localhost:7860
```

## Setup (one-time)

### 1. Install Ollama
```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com/download
```

### 2. Pull required models
```bash
ollama pull llama3.2-vision    # Vision + OCR  (~8GB)
ollama pull llama3.2           # Q&A chat      (~2GB)
ollama pull nomic-embed-text   # Embeddings    (~274MB)
```
> 💡 **Low on disk?** Skip `llama3.2-vision` and uncheck "Use vision model"
> in the UI — the agent will use PyMuPDF's native text extraction instead.

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

## Run

```bash
# Launch the Gradio web UI
python app.py
# → Open http://localhost:7860

# Or use the CLI directly
python pdf_agent.py your_document.pdf
```

## How it works

| Step | Tool | Purpose |
|------|------|---------|
| Render | `PyMuPDF (fitz)` | Convert PDF pages to PNG images at 150 DPI |
| Extract | `ollama` + `llama3.2-vision` | OCR + layout understanding via vision model |
| Chunk | Built-in | Split text into 800-char overlapping chunks |
| Embed | `chromadb` + `nomic-embed-text` | Vector embeddings stored in-memory |
| Retrieve | `chromadb` | Top-K relevant chunks per query (RAG) |
| Answer | `ollama` + `llama3.2` | LLM answers with page citations |
| UI | `gradio` | Browser app, pure Python |

## Files

```
pdf_agent.py    ← Core pipeline class (PDFAgent)
app.py          ← Gradio web UI
requirements.txt
README.md
```

## Python Usage

```python
from pdf_agent import PDFAgent

agent = PDFAgent()
summary = agent.load_pdf("report.pdf")

print(summary["title"])
print(summary["summary"])

# Multi-turn chat
print(agent.chat("What are the key findings?"))
print(agent.chat("Elaborate on the second point."))

agent.reset_chat()  # clear history, keep document
```

## Model Alternatives

| Use case | Model | Command |
|----------|-------|---------|
| Smaller/faster vision | `moondream` | `ollama pull moondream` |
| Better quality vision | `llava:13b` | `ollama pull llava:13b` |
| Faster text Q&A | `phi3:mini` | `ollama pull phi3:mini` |
| Better text Q&A | `mistral` | `ollama pull mistral` |

To switch models, edit the constants at the top of `pdf_agent.py`:
```python
VISION_MODEL = "moondream"
TEXT_MODEL   = "mistral"
```

## Next Steps

- Add `pdfplumber` for better table extraction
- Persist ChromaDB to disk for large document libraries  
- Add document comparison (load 2 PDFs, ask cross-doc questions)
- Wrap with FastAPI for a REST endpoint
