#!/bin/bash
# MedScribe - One-time setup script
# Run this first: bash scripts/setup.sh

set -e

echo "============================================"
echo "  MedScribe Setup"
echo "============================================"

# Step 1: Create virtual environment
echo ""
echo "[1/5] Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Step 2: Install dependencies
echo ""
echo "[2/5] Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Step 3: Download spaCy model (fallback if scispaCy fails)
echo ""
echo "[3/5] Downloading spaCy models..."
python -m spacy download en_core_web_sm || true

# Step 4: Check Ollama
echo ""
echo "[4/5] Checking Ollama..."
if command -v ollama &> /dev/null; then
    echo "Ollama is installed."
    echo "Pulling llama3.2 model..."
    ollama pull llama3.2
else
    echo "WARNING: Ollama is not installed!"
    echo "Install from: https://ollama.ai"
    echo "Then run: ollama pull llama3.2"
fi

# Step 5: Create directories
echo ""
echo "[5/5] Creating directories..."
mkdir -p data/audio data/processed models/whisper-medical

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo "  1. Make sure Ollama is running:  ollama serve"
echo "  2. Generate training data:       python -m src.data_pipeline"
echo "  3. Fine-tune Whisper (optional): python -m src.train"
echo "  4. Launch the demo:              python app.py"
echo ""
