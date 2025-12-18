import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer
from typing import List, Tuple

# Paths
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), "catalog_embeddings.pkl")
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "catalog_chunks.pkl")

# Load embeddings and chunks
def load_catalog():
    with open(EMBEDDINGS_PATH, 'rb') as f:
        embeddings = pickle.load(f)
    with open(CHUNKS_PATH, 'rb') as f:
        chunks = pickle.load(f)
    return np.array(embeddings), chunks

# Semantic search
def retrieve_catalog(query: str, top_k: int = 5) -> List[Tuple[str, float]]:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_emb = model.encode([query])[0]
    embeddings, chunks = load_catalog()
    # Compute cosine similarity
    sims = np.dot(embeddings, query_emb) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-8)
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [(chunks[i], float(sims[i])) for i in top_idx]

if __name__ == "__main__":
    # Example usage
    query = "Graduate Analyst, Numerical Reasoning, Technology"
    results = retrieve_catalog(query)
    for chunk, score in results:
        print(f"Score: {score:.3f}\n{chunk}\n---")
