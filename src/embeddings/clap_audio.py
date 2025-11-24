import torch
import librosa
import numpy as np
from transformers import ClapProcessor, ClapModel
from pathlib import Path
from config import CLAP_MODEL, TARGET_SR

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


def embed_audio_file(path: str, device: str = None) -> np.ndarray:
    processor, model, device = init_model(device)

    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)

    inputs = processor(
        audios=audio,
        sampling_rate=TARGET_SR,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        emb = model.get_audio_features(**inputs)

    return emb.cpu().numpy().squeeze()
