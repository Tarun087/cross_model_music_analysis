# src/config.py
from pathlib import Path

# Root of the project
ROOT = Path(".").resolve()

# Raw audio directory (your mp3 files go here)
RAW_DIR = ROOT / "data" / "raw"

# Metadata CSV path
META_FILE = ROOT / "data" / "metadata.csv"

# Processed audio (optional conversions / cleaned files)
PROCESSED_AUDIO_DIR = ROOT / "data" / "processed" / "audio"

# Directory where all embeddings will be stored
EMBED_DIR = ROOT / "data" / "processed" / "embeddings"

# CLAP HuggingFace model name
CLAP_MODEL = "laion/clap-htsat-fused"

# Sampling rate for librosa (CLAP typically uses 48 kHz)
TARGET_SR = 48000
