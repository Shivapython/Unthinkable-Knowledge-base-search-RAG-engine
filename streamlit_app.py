import asyncio
from pathlib import Path
import time
import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="UNTHINKABLE KNOWLEDGE BASE RAG ENGINE",
    page_icon="🧠",
    layout="wide",  # use wide so two-column layout has room
)

# --- Styles (background, main card, answer highlight, sticky footer, etc.) ---
st.markdown(
    """
    <style>
        /* App background */
        .stApp {
            background: linear-gradient(135deg, #eef2ff 0%, #eef9ff 45%, #ffffff 100%);
            color: #0f172a;
            font-family: "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }

        /* Main centered card (constrains width inside wide layout) */
        .main-container {
            max-width: 1100px;
            margin: 36px auto 120px; /* bottom margin to avoid overlap with sticky footer */
            padding: 28px 32px;
            background: rgba(255,255,255,0.95);
            border-radius: 18px;
            box-shadow: 0 10px 30px rgba(15,23,42,0.06);
            border: 1px solid rgba(15,23,42,0.04);
        }

        /* Header */
        .app-header {
            text-align: center;
            margin-bottom: 18px;
        }
        .app-header h1 {
            font-size: 30px;
            font-weight: 800;
            color: #0b3a8a;
            margin: 0 0 6px 0;
            letter-spacing: 1px;
        }
        .app-header p {
            margin: 0;
            font-size: 15px;
            color: #334155;
        }

        /* Two-column container */
        .col-wrapper {
            display: flex;
            gap: 22px;
            align-items: flex-start;
            flex-wrap: wrap;
        }
        .col-box {
            background: #ffffff;
            border-radius: 12px;
            padding: 18px;
            box-shadow: 0 6px 18px rgba(15,23,42,0.04);
            border: 1px solid rgba(15,23,42,0.03);
            flex: 1 1 440px; /* allows responsive columns */
        }

        /* Answer card */
        .answer-card {
            background: linear-gradient(180deg, #e6f7ff 0%, #f8feff 100%);
            border: 1px solid #cfeeff;
            padding: 20px;
            border-radius: 14px;
            box-shadow: 0 6px 20px rgba(14,165,233,0.08);
            margin-top: 16px;
        }
        .answer-title {
            font-weight: 800;
            color: #075985;
            margin-bottom: 8px;
            font-size: 18px;
        }
        .answer-text {
            font-size: 20px;
            line-height: 1.55;
            color: #0f172a;
            white-space: pre-wrap;
        }

        /* Sticky footer */
        .sticky-footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background: rgba(255,255,255,0.98);
            border-top: 1px solid rgba(15,23,42,0.06);
            padding: 10px 0;
            text-align: center;
            color: #64748b;
            font-size: 14px;
            z-index: 9999;
        }

        /* Make built-in Streamlit divs behave nicely */
        .stButton > button {
            border-radius: 8px;
        }
        .stFileUploader, .stTextInput, .stNumberInput {
            width: 100%;
        }

        /* Responsive tweaks */
        @media (max-width: 880px) {
            .main-container {
                margin: 20px;
                padding: 18px;
            }
            .col-wrapper {
                gap: 12px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Main wrapper to keep content visually constrained
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Header with title and author info
st.markdown(
    """
    <div class="app-header">
        <h1>🧠 UNTHINKABLE KNOWLEDGE BASE RAG ENGINE</h1>
        <p>Developed by <strong>Shivashlok</strong> | Reg No: <strong>22BCE8126</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)

def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_bytes = file.getbuffer()
    file_path.write_bytes(file_bytes)
    return file_path

async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )

# Prepare columns side-by-side using Streamlit columns inside our visual boxes
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<div class="col-box">', unsafe_allow_html=True)
    st.subheader("📄 Upload a PDF to Ingest")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)
    if uploaded is not None:
        with st.spinner("Uploading and triggering ingestion..."):
            path = save_uploaded_pdf(uploaded)
            # same blocking behavior as before
            asyncio.run(send_rag_ingest_event(path))
            time.sleep(0.3)
            st.success(f"✅ Triggered ingestion for: {path.name}")
            st.caption("You can upload another PDF if you like.")
    st.markdown('</div>', unsafe_allow_html=True)

# Query form in the right column
with right_col:
    st.markdown('<div class="col-box">', unsafe_allow_html=True)
    st.subheader("💬 Ask a Question About Your PDFs")

    async def send_rag_query_event(question: str, top_k: int) -> None:
        client = get_inngest_client()
        result = await client.send(
            inngest.Event(
                name="rag/query_pdf_ai",
                data={
                    "question": question,
                    "top_k": top_k,
                },
            )
        )
        return result[0]

    def _inngest_api_base() -> str:
        return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")

    def fetch_runs(event_id: str) -> list[dict]:
        url = f"{_inngest_api_base()}/events/{event_id}/runs"
        resp = requests.get(url)
        resp.raise_for_status()
        data = resp.json()
        return data.get("data", [])

    def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
        start = time.time()
        last_status = None
        while True:
            runs = fetch_runs(event_id)
            if runs:
                run = runs[0]
                status = run.get("status")
                last_status = status or last_status
                if status in ("Completed", "Succeeded", "Success", "Finished"):
                    return run.get("output") or {}
                if status in ("Failed", "Cancelled"):
                    raise RuntimeError(f"Function run {status}")
            if time.time() - start > timeout_s:
                raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
            time.sleep(poll_interval_s)

    with st.form("rag_query_form"):
        question = st.text_input("Your question")
        top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
        submitted = st.form_submit_button("Ask")

        if submitted and question.strip():
            with st.spinner("Sending event and generating answer..."):
                event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
                output = wait_for_run_output(event_id)
                answer = output.get("answer", "")
                sources = output.get("sources", [])

            # Show the answer in a highlighted card (keeps large font)
            safe_answer = answer.replace("\n", "<br>") if answer else "(No answer found)"
            st.markdown(
                f"""
                <div class="answer-card">
                    <div class="answer-title">Answer</div>
                    <div class="answer-text">{safe_answer}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Sources list
            if sources:
                sources_html = "<ul style='margin-top:8px;color:#475569;font-size:14px;'>"
                for s in sources:
                    sources_html += f"<li>{s}</li>"
                sources_html += "</ul>"
                st.markdown("<div style='font-weight:600;margin-top:8px;'>Sources</div>", unsafe_allow_html=True)
                st.markdown(sources_html, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# Sticky footer (fixed to viewport bottom)
st.markdown(
    """
    <div class="sticky-footer">
        © 2025 UNTHINKABLE KNOWLEDGE BASE RAG ENGINE — Developed by <strong>Shivashlok</strong> | Reg No: <strong>22BCE8126</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

# Close main wrapper
st.markdown('</div>', unsafe_allow_html=True)
