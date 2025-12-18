import pandas as pd
import os
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle

# Load product catalog
CATALOG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "shl_public_metadata.csv")
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), "catalog_embeddings.pkl")
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "catalog_chunks.pkl")

catalog = pd.read_csv(CATALOG_PATH)

# Prepare text chunks (combine relevant fields)
def make_chunk(row):
    return f"Assessment: {row['assessment_name']}\nCategory: {row['category']}\nUse case: {row['use_case']}\nJob level: {row['job_level']}"

chunks = catalog.apply(make_chunk, axis=1).tolist()

# Embed chunks
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks, show_progress_bar=True)

# Save embeddings and chunks
with open(EMBEDDINGS_PATH, 'wb') as f:
    pickle.dump(embeddings, f)
with open(CHUNKS_PATH, 'wb') as f:
    pickle.dump(chunks, f)

print(f"Saved {len(chunks)} catalog chunks and embeddings.")
