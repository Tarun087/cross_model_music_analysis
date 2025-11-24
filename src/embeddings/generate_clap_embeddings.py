import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # adds src/ to path


import numpy as np
import pandas as pd
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))

from config import META_FILE, EMBED_DIR
from embeddings.clap_audio import embed_audio_file
from embeddings.clap_text import embed_texts


def main(device="cpu"):
    df = pd.read_csv(META_FILE)
    audio_paths = df["file_path"].tolist()

    EMBED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[+] Generating CLAP audio embeddings for {len(audio_paths)} files...")

    audio_embs = []
    for p in tqdm(audio_paths):
        emb = embed_audio_file(p, device=device)
        audio_embs.append(emb)

    audio_embs = np.vstack(audio_embs)
    np.save(EMBED_DIR / "clap_audio_matrix.npy", audio_embs)

    print("[+] Saved:", EMBED_DIR / "clap_audio_matrix.npy")

    # Text label embeddings
    labels = sorted(df["label"].unique().tolist())
    print(f"[+] Generating CLAP text embeddings for labels: {labels}")

    label_embs = embed_texts(labels, device=device)
    np.save(EMBED_DIR / "clap_text_labels.npy", label_embs)

    with open(EMBED_DIR / "clap_text_labels.txt", "w") as f:
        f.write("\n".join(labels))

    print("[+] Saved:", EMBED_DIR / "clap_text_labels.npy")
    print("[+] Done!")


if __name__ == "__main__":
    main(device="cpu")
