from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import pickle

# File to save embeddings + texts
EMBEDDINGS_FILE = "case_embeddings.npy"
TEXTS_FILE = "case_texts.pkl"

def load_data(n_cases=200):
    dataset = load_dataset("lex_glue", "ecthr_a")
    texts = [dataset['train'][i]['text'] for i in range(n_cases)]
    return dataset, texts

def build_embeddings(texts):
    print("🔄 Loading model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("🔄 Encoding texts...")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    # Save for reuse
    np.save(EMBEDDINGS_FILE, embeddings)
    with open(TEXTS_FILE, "wb") as f:
        pickle.dump(texts, f)

    print(f"✅ Saved embeddings to {EMBEDDINGS_FILE} and texts to {TEXTS_FILE}")
    return embeddings

if __name__ == "__main__":
    dataset, texts = load_data(n_cases=200)

    # If embeddings already exist, load them
    if os.path.exists(EMBEDDINGS_FILE) and os.path.exists(TEXTS_FILE):
        print("✅ Loading existing embeddings...")
        embeddings = np.load(EMBEDDINGS_FILE)
        with open(TEXTS_FILE, "rb") as f:
            texts = pickle.load(f)
    else:
        embeddings = build_embeddings(texts)

    print("\nEmbeddings shape:", embeddings.shape)
    print("First vector (truncated):", embeddings[0][:10])
