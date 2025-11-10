import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ---------- File paths ----------
INDEX_FILE = "evidence_data/paragraph_index.faiss"
TEXTS_FILE = "evidence_data/paragraph_texts.json"
METADATA_FILE = "evidence_data/paragraph_metadata.json"

# ---------- Load resources ----------
print("🔄 Loading FAISS index...")
index = faiss.read_index(INDEX_FILE)

print("🔄 Loading paragraph texts and metadata...")
with open(TEXTS_FILE, "r") as f:
    paragraphs = json.load(f)
with open(METADATA_FILE, "r") as f:
    metadata = json.load(f)

print(f"📚 Total paragraphs loaded: {len(paragraphs)}")
print(f"📚 Total metadata entries: {len(metadata)}")

print("🔄 Loading SentenceTransformer model (LegalBERT)...")
model = SentenceTransformer("nlpaueb/legal-bert-small-uncased")

# ---------- Helper Functions ----------
def split_into_sentences(paragraph):
    """Split a paragraph into sentences using regex (no NLTK)."""
    sentences = re.split(r'(?<=[.!?])\s+', paragraph)
    return [s.strip() for s in sentences if s.strip()]

def get_top_sentences(query, paragraph, model, top_k=3, threshold=0.0):
    sentences = split_into_sentences(paragraph)
    if not sentences:
        return []

    sentence_embeddings = model.encode(sentences, convert_to_numpy=True)
    query_embedding = model.encode([query], convert_to_numpy=True)
    sims = cosine_similarity(query_embedding, sentence_embeddings)[0]

    ranked_indices = sims.argsort()[::-1]
    top_sentences = [(sentences[i], sims[i]) for i in ranked_indices if sims[i] >= threshold][:top_k]
    return top_sentences

# ---------- Interactive Search ----------
while True:
    query = input("\n❓ Enter your legal query (or type 'exit' to quit): ")
    if query.lower() == "exit":
        print("👋 Exiting. Thank you for using VerdictAI Evidence Search.")
        break

    print(f"\n🔍 Searching for relevant cases to:\n\"{query}\"")

    # Encode query
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    # Search FAISS index
    k = 5
    distances, indices = index.search(query_embedding, k)

    for rank, idx in enumerate(indices[0]):
        para = paragraphs[idx]
        meta = metadata[idx]

        # Safer metadata extraction
        case_id = meta.get("case_id", f"ECTHR_{idx}")
        para_num = meta.get("paragraph_number", "N/A")
        labels = meta.get("label", "N/A")

        # Clean and truncate paragraph for readability
        clean_para = para.strip().replace("\n", " ")
        preview = clean_para[:400] + ("..." if len(clean_para) > 400 else "")

        print("\n" + "="*70)
        print(f"📄 Case: {case_id} | Paragraph: {para_num}")
        print(f"⚖️  Label(s): {labels}")
        print("="*70)
        print(f"🧾 {preview}")

        # Highlight top matching sentences
        top_sents = get_top_sentences(query, para, model, top_k=2, threshold=0.0)
        if top_sents:
            print("\n🔹 Key Evidence Sentences:")
            for s, score in top_sents:
                print(f"- {s} (similarity: {score:.3f})")
        else:
            print("\n🔹 No strong sentence matches found.")
