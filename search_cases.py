import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Files to load
INDEX_FILE = "evidence_index.faiss"
EMBEDDINGS_FILE = "evidence_embeddings.npy"
TEXTS_FILE = "evidence_texts.json"

print("🔄 Loading resources...")
embeddings = np.load(EMBEDDINGS_FILE)
with open(TEXTS_FILE, "r") as f:
    texts = json.load(f)
index = faiss.read_index(INDEX_FILE)

print("🔄 Loading model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

while True:
    query = input("\n❓ Enter your query (or type 'exit' to quit): ").strip()
    if query.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    query_emb = model.encode([query], convert_to_numpy=True)

    print(f"\n🔍 Searching for cases similar to:\n{query}\n")

    # Search top 3 similar cases
    D, I = index.search(query_emb, k=3)

    for rank, idx in enumerate(I[0]):
        print(f"\n--- Result {rank+1} ---")
        print(texts[idx][:500], "...")
