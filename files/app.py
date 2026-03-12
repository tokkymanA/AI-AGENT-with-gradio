"""
PDF AI Agent — Gradio UI
Pure Python interface, runs in your browser at http://localhost:7860
"""

import gradio as gr
import threading
from pathlib import Path
from pdf_agent_ollama import PDFAgent, check_ollama_models, VISION_MODEL, TEXT_MODEL, EMBED_MODEL

# ── Global agent instance ──────────────────────────────────────────────────────
agent = PDFAgent()
status_log = []


# ── Model check banner ─────────────────────────────────────────────────────────
def get_model_status() -> str:
    models = check_ollama_models()
    lines = []
    checks = [
        (VISION_MODEL, models["vision"],  "Vision / OCR"),
        (TEXT_MODEL,   models["text"],    "Q&A / Chat"),
        (EMBED_MODEL,  models["embed"],   "Embeddings"),
    ]
    for model, ok, role in checks:
        icon = "✅" if ok else "❌"
        hint = "" if ok else f"  →  ollama pull {model}"
        lines.append(f"{icon} **{model}** ({role}){hint}")
    return "\n".join(lines)


# ── Upload + process ───────────────────────────────────────────────────────────
def process_pdf(pdf_file, use_vision: bool, progress=gr.Progress()):
    if pdf_file is None:
        return (
            gr.update(value="⚠️ Please upload a PDF file."),
            gr.update(value=""),
            gr.update(value=""),
            [],
        )

    log_lines = []

    def on_status(msg):
        log_lines.append(msg)

    agent.set_status_callback(on_status)

    try:
        progress(0, desc="Starting pipeline...")
        summary = agent.load_pdf(pdf_file.name, use_vision=use_vision)
        progress(1, desc="Done!")

        # Format summary card
        topics = ", ".join(summary.get("key_topics", []))
        findings = "\n".join(f"• {f}" for f in summary.get("key_findings", []))
        summary_md = f"""### 📋 {summary.get('title', 'Document')}

**Type:** {summary.get('document_type', 'N/A')} &nbsp;|&nbsp; **Language:** {summary.get('language', 'N/A')} &nbsp;|&nbsp; **Pages:** {agent.page_count}

{summary.get('summary', '')}

**Key Topics:** {topics}

**Key Findings:**
{findings}
"""
        log_text = "\n".join(log_lines)
        return (
            gr.update(value="✅ Document loaded and ready!"),
            gr.update(value=summary_md),
            gr.update(value=log_text),
            [],  # clear chat
        )

    except Exception as e:
        return (
            gr.update(value=f"❌ Error: {e}"),
            gr.update(value=""),
            gr.update(value="\n".join(log_lines)),
            [],
        )


# ── Chat ───────────────────────────────────────────────────────────────────────
def chat(message: str, history: list):
    if not message.strip():
        return history, ""

    if not agent.full_context:
        history.append((message, "⚠️ Please upload and process a PDF first."))
        return history, ""

    answer = agent.chat(message)
    history.append((message, answer))
    return history, ""


def reset_chat():
    agent.reset_chat()
    return [], "💬 Conversation cleared."


def clear_all():
    agent.reset_chat()
    return [], "", "", "", "Upload a PDF to get started."


# ── Gradio UI ──────────────────────────────────────────────────────────────────
CSS = """
#title { text-align: center; font-size: 1.6em; font-weight: 700; margin-bottom: 0; }
#subtitle { text-align: center; color: #888; margin-bottom: 1rem; }
#chatbot .user { background: #1e3a5f; }
#chatbot .bot  { background: #1a1a2e; }
.status-ok   { color: #4ade80 !important; }
.status-err  { color: #f87171 !important; }
footer { display: none !important; }
"""

SUGGESTED_QUESTIONS = [
    "Summarise this document in 3 bullet points.",
    "What are the main findings or conclusions?",
    "Are there any tables or figures? Describe them.",
    "What is the document about?",
]

with gr.Blocks(theme=gr.themes.Soft(primary_hue="violet"), css=CSS) as demo:

    # ── Header ──────────────────────────────────────────────────────────────────
    gr.Markdown("# 🤖 PDF Intelligence Agent", elem_id="title")
    gr.Markdown("*Fully local · Ollama · ChromaDB · sentence-transformers · Zero API keys*", elem_id="subtitle")

    # ── Model status ────────────────────────────────────────────────────────────
    with gr.Accordion("🔧 Ollama Model Status", open=False):
        model_status_md = gr.Markdown(get_model_status())
        refresh_btn = gr.Button("🔄 Refresh", size="sm", variant="secondary")
        refresh_btn.click(fn=get_model_status, outputs=model_status_md)

    gr.Markdown("---")

    with gr.Row(equal_height=False):

        # ── Left column: Upload + Summary ────────────────────────────────────────
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("### 📂 Load Document")

            pdf_input = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                height=120,
            )

            use_vision_toggle = gr.Checkbox(
                label="Use vision model for OCR (recommended for scanned PDFs)",
                value=True,
            )

            process_btn = gr.Button("⚡ Process PDF", variant="primary", size="lg")
            status_box = gr.Textbox(
                label="Status",
                value="Upload a PDF to get started.",
                interactive=False,
                lines=1,
            )

            gr.Markdown("### 📋 Document Summary")
            summary_md = gr.Markdown("*No document loaded yet.*")

            with gr.Accordion("📜 Processing Log", open=False):
                log_box = gr.Textbox(
                    label="",
                    lines=10,
                    interactive=False,
                )

        # ── Right column: Chat ────────────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Ask Questions")

            chatbot = gr.Chatbot(
                elem_id="chatbot",
                height=420,
                show_label=False,
                placeholder="*Load a PDF on the left, then ask anything about it…*",
            )

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question about your document…",
                    show_label=False,
                    scale=5,
                    container=False,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1, min_width=80)

            # Suggested questions
            gr.Markdown("**💡 Try asking:**")
            with gr.Row():
                for q in SUGGESTED_QUESTIONS[:2]:
                    gr.Button(q, size="sm", variant="secondary").click(
                        fn=lambda x=q: x, outputs=msg_input
                    )
            with gr.Row():
                for q in SUGGESTED_QUESTIONS[2:]:
                    gr.Button(q, size="sm", variant="secondary").click(
                        fn=lambda x=q: x, outputs=msg_input
                    )

            with gr.Row():
                reset_btn = gr.Button("🗑 Clear Chat", variant="secondary", size="sm")
                clear_all_btn = gr.Button("🔄 Reset All", variant="stop", size="sm")

            chat_status = gr.Textbox(
                show_label=False, interactive=False, visible=True,
                value="", lines=1, container=False,
            )

    # ── Events ───────────────────────────────────────────────────────────────────
    process_btn.click(
        fn=process_pdf,
        inputs=[pdf_input, use_vision_toggle],
        outputs=[status_box, summary_md, log_box, chatbot],
    )

    send_btn.click(
        fn=chat,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, msg_input],
    )

    msg_input.submit(
        fn=chat,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, msg_input],
    )

    reset_btn.click(fn=reset_chat, outputs=[chatbot, chat_status])

    clear_all_btn.click(
        fn=clear_all,
        outputs=[chatbot, summary_md, log_box, msg_input, status_box],
    )

    gr.Markdown(
        "---\n*Runs 100% locally. No data leaves your machine. "
        "Models: `llama3.2-vision` · `llama3.2` · `nomic-embed-text`*",
        elem_id="subtitle",
    )


# ── Launch ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Starting PDF Agent UI...")
    print("   Open your browser at: http://localhost:7860\n")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
