import os
import pickle
import openai
import json
#import faiss
import numpy as np
from utils import get_env
from sklearn.neighbors import NearestNeighbors



INDEX_PATH = get_env("FAISS_INDEX_PATH", "./index/Faiss.index")
ID_MAP_PATH = os.path.splitext(INDEX_PATH)[0] + "_ids.pkl"
EMBED_MODEL = get_env("EMBEDDING_MODEL", "text-embedding-3-small")
TOP_K = int(get_env("TOP_K", 4))


class Retriever:


    def __init__(self, embeddings_file="embeddings.npy", index_file="index.json"):
        self.embeddings = np.load(embeddings_file)
        with open(index_file, "r", encoding="utf-8") as f:
            self.docs = json.load(f)["docs"]

        self.index = NearestNeighbors(n_neighbors=3, metric="cosine")
        self.index.fit(self.embeddings)

    def search(self, query_vec):
        distances, indices = self.index.kneighbors(query_vec.reshape(1, -1))
        results = [(self.docs[i], 1 - distances[0][j]) for j, i in enumerate(indices[0])]
        return results


