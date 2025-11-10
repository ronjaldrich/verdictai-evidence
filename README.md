# ⚖️ VerdictAI – Legal Evidence Retrieval System

VerdictAI is an AI-powered legal research assistant that retrieves and summarizes relevant precedents from the European Court of Human Rights (ECHR) dataset using **LegalBERT** and **FAISS**.

## 🚀 Features
- Semantic search for legal precedents using LegalBERT-small
- CrossEncoder reranking for precision
- Explainable AI highlighting key evidence sentences
- AI-generated summaries using T5-small
- PDF report generation and query history
- Built with Streamlit for an interactive UI

## 🧱 Tech Stack
- Python, PyTorch
- SentenceTransformers (LegalBERT, CrossEncoder)
- FAISS for vector search
- Streamlit for frontend
- FPDF2 for reports

## 🧠 Setup Instructions
```bash
git clone https://github.com/<your-username>/verdictai-evidence.git
cd verdictai-evidence
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python build_embeddings.py
streamlit run app_streamlit.py

