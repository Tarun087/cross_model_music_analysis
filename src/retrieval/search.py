import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pickle
import faiss

from config import EMBED_DIR
from embeddings.clap_text import embed_texts


class AudioSearchEngine:
    def __init__(self, index_path="faiss_index/index.faiss", meta_path="faiss_index/index.pkl", device="cpu"):
        print("[+] Loading FAISS index...")
        self.index = faiss.read_index(index_path)

        print("[+] Loading metadata...")
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        self.device = device

    def search(self, query: str, k: int = 5):
        print(f"[+] Searching for: {query}")

        # embed query text
        text_emb = embed_texts([query], device=self.device).astype("float32")

        # FAISS search
        distances, indices = self.index.search(text_emb, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            row = self.metadata.iloc[idx]
            results.append({
                "file_path": row["file_path"],
                "label": row["label"],
                "distance": float(dist)
            })

        return results


if __name__ == "__main__":
    engine = AudioSearchEngine()

    while True:
        query = input("\nEnter your search query (or 'exit'): ")
        if query.lower() == "exit":
            break

        results = engine.search(query, k=5)
        print("\nTop Results:")
        for r in results:
            print(r)
