#!/bin/bash
# MedScribe - Training pipeline
# Run: bash scripts/run_training.sh

set -e

echo "============================================"
echo "  MedScribe Training Pipeline"
echo "============================================"

# Activate venv
source venv/bin/activate

# Step 1: Generate synthetic training data
echo ""
echo "[1/2] Generating synthetic medical audio..."
echo "This will download MTSamples and create TTS audio files."
python -m src.data_pipeline

# Step 2: Fine-tune Whisper
echo ""
echo "[2/2] Fine-tuning Whisper Small with LoRA..."
echo "This may take 1-2 hours on M4 Air."
python -m src.train

echo ""
echo "============================================"
echo "  Training complete!"
echo "============================================"
echo "  Fine-tuned model saved to: models/whisper-medical/lora-adapter/"
echo "  Launch demo: python app.py"
echo ""
