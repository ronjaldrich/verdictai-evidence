import json
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import faiss

# ---------- Configuration ----------
MODEL_NAME = "nlpaueb/legal-bert-small-uncased"
INDEX_PATH = "evidence_data/paragraph_index.faiss"
TEXTS_PATH = "evidence_data/paragraph_texts.json"
META_PATH = "evidence_data/paragraph_metadata.json"

BATCH_SIZE = 16  # safe for 16GB RAM

print(f"🔍 Using model: {MODEL_NAME}")
print("🔄 Loading model...")
model = SentenceTransformer(MODEL_NAME, device="cpu")

# ---------- Load dataset ----------
print("🔄 Loading dataset (lex_glue/ecthr_a)...")
dataset = load_dataset("lex_glue", "ecthr_a", split="train")

print("🔄 Splitting each case into paragraphs...")
paragraphs = []
metadata = []

for i, case in enumerate(dataset):
    case_text = case["text"]

    # FIX: If the text is a list, join it into one string
    if isinstance(case_text, list):
        case_text = "\n".join(case_text)

    # Split into paragraphs
    paras = case_text.split("\n\n")
    for j, para in enumerate(paras):
        para = para.strip()
        if len(para) > 50:  # ignore very short text
            paragraphs.append(para)
            metadata.append({
                "case_id": f"ECTHR_{i}",
                "paragraph_number": j + 1,
                "label": dataset[i]["labels"],  # optional: adds article/violation codes
            })

print(f"📚 Total paragraphs: {len(paragraphs)}")

# ---------- Encode embeddings ----------
print("🔄 Encoding paragraphs (this may take a while)...")

embeddings = []
for i in tqdm(range(0, len(paragraphs), BATCH_SIZE)):
    batch = paragraphs[i : i + BATCH_SIZE]
    batch_embeddings = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
    embeddings.append(batch_embeddings)

embeddings = np.vstack(embeddings)

print("✅ Encoding complete.")
print(f"💾 Embedding shape: {embeddings.shape}")

# ---------- Save FAISS index ----------
print("🔄 Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)
faiss.write_index(index, INDEX_PATH)

# ---------- Save data ----------
print("💾 Saving text and metadata...")
with open(TEXTS_PATH, "w") as f:
    json.dump(paragraphs, f)
with open(META_PATH, "w") as f:
    json.dump(metadata, f)

print("✅ All done! Index and data saved in 'evidence_data/' folder.")
