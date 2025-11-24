import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

from config import META_FILE

# Embedders
from embeddings.clap_audio import embed_audio_file
from embeddings.clap_text import embed_texts
from embeddings.wav2vec_audio import embed_wav2vec_audio
from embeddings.baseline_text_embeddings import get_baseline_text_embeddings

# Projection layer
from evaluation.projector import Projector


def evaluate(model_name, audio_func, text_embs, labels, audio_paths, projector_audio, projector_text):
    print(f"\n========== Evaluating {model_name} ==========")

    predictions = []
    text_embs = text_embs.astype("float32")
    projected_text = projector_text.apply(text_embs)

    for path in audio_paths:
        audio_emb = audio_func(path)
        projected_audio = projector_audio.apply(audio_emb.astype("float32"))

        sims = projected_audio @ projected_text.T
        pred = labels[np.argmax(sims)]
        predictions.append(pred)

    df = pd.read_csv(META_FILE)
    true_labels = df["label"].tolist()

    cm = confusion_matrix(true_labels, predictions, labels=labels)
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(true_labels, predictions, target_names=labels))


def main():
    df = pd.read_csv(META_FILE)
    audio_paths = df["file_path"].tolist()
    label_names = sorted(df["label"].unique().tolist())

    # CLAP text embeddings
    clap_text = np.load("data/processed/embeddings/clap_text_labels.npy")

    # Baseline text embeddings (384 dims)
    baseline_text = get_baseline_text_embeddings(label_names)

    # Projection layers
    TARGET_DIM = 256

    proj_clap = Projector(input_dim=clap_text.shape[1], target_dim=TARGET_DIM)
    proj_base = Projector(input_dim=baseline_text.shape[1], target_dim=TARGET_DIM)
    proj_w2v2 = Projector(input_dim=768, target_dim=TARGET_DIM)   # Wav2Vec2

    # 1. CLAP
    evaluate(
        "CLAP",
        embed_audio_file,
        clap_text,
        label_names,
        audio_paths,
        projector_audio=proj_clap,
        projector_text=proj_clap
    )

    # 2. Wav2Vec2
    evaluate(
        "Wav2Vec2",
        embed_wav2vec_audio,
        baseline_text,
        label_names,
        audio_paths,
        projector_audio=proj_w2v2,
        projector_text=proj_base
    )


if __name__ == "__main__":
    main()
