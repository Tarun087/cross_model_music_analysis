import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import faiss
from config import EMBED_DIR, META_FILE
from pathlib import Path
import pickle

def build_faiss_index():
    print("[+] Loading audio embeddings...")
    audio_embs = np.load(EMBED_DIR / "clap_audio_matrix.npy").astype("float32")

    print("[+] Loading metadata...")
    df = pd.read_csv(META_FILE)

    print("[+] Creating FAISS index...")
    d = audio_embs.shape[1]  # embedding dimension
    index = faiss.IndexFlatL2(d)  # L2 similarity
    index.add(audio_embs)

    print(f"[+] Total embeddings indexed: {index.ntotal}")

    # Save FAISS index
    index_path = Path("faiss_index/index.faiss")
    pickle_path = Path("faiss_index/index.pkl")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    # save metadata with index
    with open(pickle_path, "wb") as f:
        pickle.dump(df, f)

    print(f"[+] Saved FAISS index to {index_path}")
    print(f"[+] Saved metadata to {pickle_path}")


if __name__ == "__main__":
    build_faiss_index()
