import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import re
import streamlit as st
from transformers import pipeline
from fpdf import FPDF
import io
import unicodedata
import re
import datetime


# ---------- CONFIG ----------
INDEX_FILE = "evidence_data/paragraph_index.faiss"
TEXTS_FILE = "evidence_data/paragraph_texts.json"
METADATA_FILE = "evidence_data/paragraph_metadata.json"
MODEL_NAME = "nlpaueb/legal-bert-small-uncased"

# ---------- STYLING ----------
st.set_page_config(page_title="VerdictAI Evidence Search", layout="wide")

st.markdown("""
<style>
:root {
    --bg-light: #f7f9fb;
    --bg-dark: #0e1117;
    --text-light: #1c1c1c;
    --text-dark: #f0f2f6;
    --card-light: #ffffff;
    --card-dark: #1a1d23;
    --accent: #3478f6;
    --border: #e3e6ea;
}

html, body, [class*="stApp"] {
    background-color: var(--bg-light);
    color: var(--text-light);
}

@media (prefers-color-scheme: dark) {
    html, body, [class*="stApp"] {
        background-color: var(--bg-dark);
        color: var(--text-dark);
    }
}

.stTextInput > div > div > input {
    border-radius: 12px;
    border: 1px solid #cfcfcf;
    padding: 10px;
    font-size: 16px;
}

.case-card {
    background-color: var(--card-light);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}

@media (prefers-color-scheme: dark) {
    .case-card {
        background-color: var(--card-dark);
        border-color: #2b2f36;
        box-shadow: 0 2px 8px rgba(255,255,255,0.05);
    }
}

.case-header {
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 5px;
}

.evidence {
    background-color: rgba(52,120,246,0.08);
    border-left: 4px solid var(--accent);
    padding: 8px 12px;
    border-radius: 5px;
    margin: 5px 0;
    color: inherit;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown("""
<div style='text-align:center; margin-bottom:30px;'>
    <h1 style='color:#3478f6;'>⚖️ VerdictAI</h1>
    <p style='color:gray;'>Intelligent Legal Evidence Search powered by LegalBERT</p>
    <hr style='border: 1px solid #444;'>
</div>
""", unsafe_allow_html=True)

# ---------- LOAD MODEL & DATA ----------
@st.cache_resource
def load_model_and_data():
    model = SentenceTransformer(MODEL_NAME)
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    index = faiss.read_index(INDEX_FILE)
    with open(TEXTS_FILE, "r") as f:
        paragraphs = json.load(f)
    with open(METADATA_FILE, "r") as f:
        metadata = json.load(f)
    return model, reranker, index, paragraphs, metadata

model, reranker, index, paragraphs, metadata = load_model_and_data()

@st.cache_resource
def load_summarizer():
    summarizer = pipeline(
        "summarization",
        model="t5-small",
        tokenizer="t5-small",
    )
    return summarizer

summarizer = load_summarizer()

# ---------- HELPERS ----------
def split_into_sentences(paragraph):
    sentences = re.split(r'(?<=[.!?])\s+', paragraph)
    return [s.strip() for s in sentences if s.strip()]

def get_top_sentences(query, paragraph, model, top_k=2, threshold=0.0):
    sentences = split_into_sentences(paragraph)
    if not sentences:
        return []
    sentence_embeddings = model.encode(sentences, convert_to_numpy=True)
    query_embedding = model.encode([query], convert_to_numpy=True)
    sims = cosine_similarity(query_embedding, sentence_embeddings)[0]
    ranked_indices = sims.argsort()[::-1]
    top_sentences = [(sentences[i], sims[i]) for i in ranked_indices if sims[i] >= threshold][:top_k]
    return top_sentences

from fpdf import FPDF
import io
import unicodedata
import re

def generate_pdf_report(query, top_results, summary_text):
    def safe_text(s):
        """Clean string to avoid width and encoding errors in FPDF."""
        if not isinstance(s, str):
            s = str(s)
        # Normalize to remove accents and hidden unicode
        s = unicodedata.normalize("NFKD", s)
        # Remove zero-width and invisible characters
        s = re.sub(r'[\u200B-\u200F\uFEFF\u202A-\u202E]', '', s)
        # Replace any non-printable/control characters
        s = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', s)
        # Encode safely to Latin-1
        s = (
            s.encode("latin-1", "ignore")
            .decode("latin-1")
            .replace("\n", " ")
            .replace("\r", " ")
            .strip()
        )
        # Collapse multiple spaces
        s = re.sub(r"\s+", " ", s)
        return s or " "

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ---------- HEADER ----------
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, safe_text("VerdictAI Legal Evidence Report"), ln=True, align="C")

    pdf.set_font("Helvetica", "", 12)
    pdf.ln(10)
    pdf.multi_cell(0, 8, safe_text(f"Legal Query: {query}"))
    pdf.ln(5)
    pdf.cell(0, 10, safe_text("Top Retrieved Cases:"), ln=True)

    # ---------- CASE RESULTS ----------
    for idx, (para, meta, score) in enumerate(top_results, start=1):
        case_id = meta.get("case_id", f"ECTHR_{idx}")
        para_num = meta.get("paragraph_number", "N/A")

        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 8, safe_text(f"\nCase {idx}: {case_id} (Paragraph {para_num})"))

        pdf.set_font("Helvetica", "", 11)

        # Defensive handling of score formatting
        try:
            score_value = float(score)
        except Exception:
            score_value = 0.0
        score_str = safe_text(f"Relevance Score: {round(score_value * 100, 2)}%")

        # Force-fit short text into the line
        pdf.cell(0, 6, score_str, ln=True)

        # Paragraph text
        clean_para = safe_text(para)
        if len(clean_para) > 700:
            clean_para = clean_para[:700] + "..."
        pdf.multi_cell(0, 7, clean_para)
        pdf.ln(4)

    # ---------- SUMMARY ----------
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, safe_text("AI-Generated Summary:"), ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 7, safe_text(summary_text))

    # ---------- OUTPUT ----------
    pdf_bytes = io.BytesIO()
    pdf.output(pdf_bytes)
    pdf_bytes.seek(0)
    return pdf_bytes

# ---------- QUERY HISTORY ----------
if "query_history" not in st.session_state:
    st.session_state.query_history = []

# Sidebar UI for past queries
st.sidebar.title("🕓 Query History")

if st.session_state.query_history:
    selected_past = st.sidebar.radio(
        "Select a past query to re-run:",
        st.session_state.query_history,
        label_visibility="collapsed"
    )
    if st.sidebar.button("🔁 Re-run selected query"):
        query = selected_past
else:
    st.sidebar.info("No queries yet. Your recent searches will appear here.")


# ---------- UI ----------
query = st.text_input("🔎 Enter your legal query:", placeholder="e.g. Freedom of expression violation")

if query:
    st.markdown(f"<h4>🔍 Results for: <span style='color:#2563eb;'>{query}</span></h4>", unsafe_allow_html=True)

    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, 20)  # get top 20 from FAISS

    # Candidate paragraphs
    candidate_paragraphs = [paragraphs[i] for i in indices[0]]
    candidate_metadata = [metadata[i] for i in indices[0]]

    # Step 4: Re-rank candidates using the cross-encoder
    pairs = [(query, para) for para in candidate_paragraphs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(candidate_paragraphs, candidate_metadata, scores), key=lambda x: x[2], reverse=True)
    top_results = ranked[:5]  # final top 5 after reranking

    for idx, (para, meta, score) in enumerate(top_results, start=1):
        case_id = meta.get("case_id", f"ECTHR_{idx}")
        para_num = meta.get("paragraph_number", "N/A")
        clean_para = para.strip().replace("\n", " ")

        st.markdown("<div class='case-card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='case-header'>📄 Case: {case_id} | Paragraph {para_num}</div>", unsafe_allow_html=True)
        st.markdown(f"<p style='font-size:15px; line-height:1.6;'>{clean_para[:700]}{'...' if len(clean_para)>700 else ''}</p>", unsafe_allow_html=True)

        # ---- Visual Explainability: Similarity Strength Bars ----
        top_sents = get_top_sentences(query, para, model, top_k=3)
        if top_sents:
            st.markdown("**🔑 Key Evidence Sentences (with Relevance Strength):**")
            for s, s_score in top_sents:
                # Normalize similarity score (-1 to 1) → 0% to 100%
                bar_width = min(max((s_score + 1) * 50, 5), 100)
                st.markdown(f"""
                <div style='margin:8px 0;'>
                    <div class='evidence'>{s}</div>
                    <div style='height:6px; background:#e0e0e0; border-radius:3px; margin-top:4px;'>
                        <div style='width:{bar_width}%; background:#3478f6; height:6px; border-radius:3px;'></div>
                    </div>
                    <small>Relevance Score: {s_score:.3f}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No strong matching sentences found.")


    # --------- Summarization Step ----------
    st.markdown("### 🧾 Case Summary (AI-Generated)")

    # Combine top 3 paragraphs
    summary_input = " ".join([p.strip() for p, _, _ in top_results[:3]])

    # Limit input length to avoid memory spikes
    max_input_len = 2000
    if len(summary_input) > max_input_len:
        summary_input = summary_input[:max_input_len]

    with st.spinner("🧠 Analyzing and summarizing key legal findings..."):
        summary_output = summarizer(
            "summarize: " + summary_input,
            max_length=180,
            min_length=60,
            do_sample=False
        )
        summary_text = summary_output[0]["summary_text"]

    # Show result
    st.success("✅ Summary ready:")
    st.markdown(
        f"""
        <div style='
            background-color: var(--summary-bg, #f1f4ff);
            color: var(--summary-text, #111);
            padding: 18px;
            border-radius: 10px;
            line-height: 1.6;
            font-size: 15px;
            font-weight: 400;
        '>
            {summary_text}
        </div>

        <style>
        @media (prefers-color-scheme: dark) {{
            div[style*="--summary-bg"] {{
                background-color: #1e2532 !important;
                color: #f5f7fa !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
    # ---------- Save Query to History ----------
    # Save the query to history (avoid duplicates)
    if query not in st.session_state.query_history:
        st.session_state.query_history.insert(0, query)

    # Keep only latest 5 queries
    st.session_state.query_history = st.session_state.query_history[:5]


    # --------- Generate PDF Report ----------
    if st.button("📄 Generate Legal Report"):
        with st.spinner("🧾 Generating report..."):
            pdf_bytes = generate_pdf_report(query, top_results, summary_text)
            st.download_button(
                label="⬇️ Download VerdictAI Report",
                data=pdf_bytes,
                file_name=f"VerdictAI_Report_{query.replace(' ', '_')}.pdf",
                mime="application/pdf"
            )
