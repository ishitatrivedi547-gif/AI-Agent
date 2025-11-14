import os
import json
from http import client
import numpy as np
from sklearn.neighbors import NearestNeighbors

# Paths
DOCS_DIR = "docs"
INDEX_FILE = "index.json"
EMBEDDINGS_FILE = "embeddings.npy"

def get_embedding(text: str):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"   # or "text-embedding-3-large"
    )
    return np.array(response.data[0].embedding, dtype="float32")

# Dummy embedding function (replace with your own if you use OpenAI or another model)
#def get_embedding(text):
    # Simple numeric embedding (for example purposes only)
    #return np.random.rand(384).astype("float32")

def build_index():
    print("Building index...")

    # Collect documents
    docs = []
    for filename in os.listdir(DOCS_DIR):
        if filename.endswith(".txt"):
            with open(os.path.join(DOCS_DIR, filename), "r", encoding="utf-8") as f:
                docs.append(f.read())

    if not docs:
        raise RuntimeError("No documents found in the docs/ folder")

    # Create embeddings
    print("Generating embeddings...")
    embeddings = np.array([get_embedding(doc) for doc in docs])

    # Save embeddings for later use
    np.save(EMBEDDINGS_FILE, embeddings)

    # Build index using NearestNeighbors
    print("Creating index...")
    index = NearestNeighbors(n_neighbors=3, metric="cosine")
    index.fit(embeddings)

    # Save document list and basic info
    index_data = {
        "docs": [os.path.join(DOCS_DIR, f) for f in os.listdir(DOCS_DIR) if f.endswith(".txt")],
    }

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)

    print("✅ Index built successfully!")
    print(f"Saved embeddings to {EMBEDDINGS_FILE} and index info to {INDEX_FILE}")

def search(query):
    # Load embeddings and docs
    embeddings = np.load(EMBEDDINGS_FILE)
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        index_data = json.load(f)
    docs = index_data["docs"]

    # Create NearestNeighbors instance
    index = NearestNeighbors(n_neighbors=3, metric="cosine")
    index.fit(embeddings)

    # Create query embedding
    query_vec = get_embedding(query).reshape(1, -1)

    # Search for nearest docs
    distances, indices = index.kneighbors(query_vec)

    print("\nTop matching documents:")
    for i, idx in enumerate(indices[0]):
        print(f"{i+1}. {docs[idx]} (similarity: {1 - distances[0][i]:.3f})")

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python indexer.py build|search <query>")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "build":
        build_index()
    elif cmd == "search":
        if len(sys.argv) < 3:
            print("Please provide a search query, e.g. `python indexer.py search refund policy`")
            sys.exit(1)
        query = " ".join(sys.argv[2:])
        search(query)
    else:
        print(f"Unknown command: {cmd}")
