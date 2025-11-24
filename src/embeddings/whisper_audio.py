import torch
import librosa
import numpy as np
from transformers import WhisperProcessor, WhisperModel
from config import TARGET_SR

_processor = None
_model = None
_device = None

def init_whisper(device=None):
    global _processor, _model, _device
    if _processor is None:
        _processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    if _model is None:
        _model = WhisperModel.from_pretrained("openai/whisper-small")

    if device:
        _device = torch.device(device)
    else:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _model.to(_device)
    return _processor, _model, _device

def embed_whisper_audio(path, device=None):
    processor, model, device = init_whisper(device)
    audio, _ = librosa.load(path, sr=TARGET_SR)

    inputs = processor(audio, sampling_rate=TARGET_SR, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state.mean(dim=1)

    return emb.cpu().numpy().squeeze()
