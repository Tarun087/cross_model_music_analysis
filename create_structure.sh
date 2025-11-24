#!/bin/bash

# Create main structure
mkdir -p data/raw/drums
mkdir -p data/raw/keys
mkdir -p data/processed/audio
mkdir -p data/processed/embeddings

mkdir -p src
mkdir -p src/preprocess
mkdir -p src/embeddings
mkdir -p src/indexing
mkdir -p src/retrieval
mkdir -p src/evaluation

mkdir -p notebooks
mkdir -p faiss_index

# Create placeholder Python files
touch src/config.py

touch src/preprocess/__init__.py
touch src/preprocess/audio_cleaner.py
touch src/preprocess/prepare_dataset.py

touch src/embeddings/__init__.py
touch src/embeddings/clap_audio.py
touch src/embeddings/clap_text.py
touch src/embeddings/wav2vec_audio.py
touch src/embeddings/baseline_text_embeddings.py

touch src/indexing/__init__.py
touch src/indexing/build_faiss.py
touch src/indexing/load_faiss.py

touch src/retrieval/__init__.py
touch src/retrieval/search.py
touch src/retrieval/chatbot_pipeline.py

touch src/evaluation/__init__.py
touch src/evaluation/confusion_matrix.py
touch src/evaluation/compare_models.py
touch src/evaluation/report_generator.py

# Create notebook placeholders
touch notebooks/01_generate_embeddings.ipynb
touch notebooks/02_build_faiss_index.ipynb
touch notebooks/03_evaluate_models.ipynb
touch notebooks/04_retrieval_demo.ipynb

echo "Folder structure created successfully!"
