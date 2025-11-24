import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from config import EMBED_DIR, META_FILE


def main():
    print("[+] Loading embeddings...")

    audio_embs = np.load(EMBED_DIR / "clap_audio_matrix.npy")
    text_embs = np.load(EMBED_DIR / "clap_text_labels.npy")

    # load label names in correct order
    with open(EMBED_DIR / "clap_text_labels.txt", "r") as f:
        label_names = [line.strip() for line in f.readlines()]

    df = pd.read_csv(META_FILE)
    true_labels = df["label"].tolist()

    label_to_idx = {label: i for i, label in enumerate(label_names)}

    print("[+] Computing predictions...")
    predictions = []

    for audio_vec in audio_embs:
        similarities = audio_vec @ text_embs.T   # cosine-like dot similarity
        pred_idx = np.argmax(similarities)
        predictions.append(label_names[pred_idx])

    # Confusion matrix
    cm = confusion_matrix(true_labels, predictions, labels=label_names)

    print("\n=== Confusion Matrix ===")
    print("Labels:", label_names)
    print(cm)

    print("\n=== Classification Report ===")
    print(classification_report(true_labels, predictions, target_names=label_names))

if __name__ == "__main__":
    main()
