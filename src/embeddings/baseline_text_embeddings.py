import numpy as np
from sentence_transformers import SentenceTransformer

_model = None

def get_baseline_text_embeddings(labels):
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    emb = _model.encode(labels, convert_to_numpy=True)
    return emb
