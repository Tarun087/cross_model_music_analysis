import torch
import numpy as np
from transformers import ClapProcessor, ClapModel
from config import CLAP_MODEL

_processor = None
_model = None
_device = None


def init_model(device: str = None):
    global _processor, _model, _device

    if _processor is None:
        _processor = ClapProcessor.from_pretrained(CLAP_MODEL)
    if _model is None:
        _model = ClapModel.from_pretrained(CLAP_MODEL)

    if device:
        _device = torch.device(device)
    else:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _model.to(_device)
    return _processor, _model, _device


def embed_texts(texts, device: str = None):
    processor, model, device = init_model(device)

    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        emb = model.get_text_features(**inputs)

    return emb.cpu().numpy()
