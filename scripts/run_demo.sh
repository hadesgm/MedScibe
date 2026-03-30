#!/bin/bash
# MedScribe - Launch demo
# Run: bash scripts/run_demo.sh

set -e

# Activate venv
source venv/bin/activate

# Check Ollama is running
echo "Checking Ollama..."
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "Ollama is not running. Starting it..."
    ollama serve &
    sleep 3
fi

echo ""
echo "============================================"
echo "  Launching MedScribe Demo"
echo "============================================"
echo "  Open http://localhost:7860 in your browser"
echo "============================================"
echo ""

python app.py
