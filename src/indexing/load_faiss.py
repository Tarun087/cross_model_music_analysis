import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import faiss
import pickle
import pandas as pd


class FAISSLoader:
    def __init__(self, index_path="faiss_index/index.faiss", metadata_path="faiss_index/index.pkl"):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.metadata = None

    def load(self):
        print("[+] Loading FAISS index from:", self.index_path)
        self.index = faiss.read_index(self.index_path)

        print("[+] Loading metadata from:", self.metadata_path)
        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        print("[+] FAISS index + metadata loaded successfully")
        return self.index, self.metadata


if __name__ == "__main__":
    loader = FAISSLoader()
    idx, meta = loader.load()

    print("\nIndex size:", idx.ntotal)
    print("Metadata rows:", len(meta))
