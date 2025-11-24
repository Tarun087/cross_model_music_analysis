import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model

W2V2_SR = 16000   # Wav2Vec2 required sampling rate

_processor = None
_model = None
_device = None


def init_wav2vec(device=None):
    global _processor, _model, _device

    if _processor is None:
        _processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    if _model is None:
        _model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")

    if device:
        _device = torch.device(device)
    else:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _model.to(_device)
    return _processor, _model, _device


def embed_wav2vec_audio(path, device=None):
    processor, model, device = init_wav2vec(device)

    # Load audio and RESAMPLE for Wav2Vec2
    audio, _ = librosa.load(path, sr=W2V2_SR)

    inputs = processor(audio, sampling_rate=W2V2_SR, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state.mean(dim=1)  # mean pooling

    return emb.cpu().numpy().squeeze()
