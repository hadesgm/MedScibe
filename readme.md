# MedScribe - Medical Speech-to-Text SOAP Note Generator

A privacy-first, end-to-end system that converts doctor dictations into structured SOAP clinical notes. All processing runs locally — no data leaves your machine.

## Architecture

```
🎤 Audio Input (Mic / File)
       │
       ▼
┌──────────────────┐
│  Whisper Small    │  Fine-tuned with LoRA on medical audio
│  (ASR)           │
└────────┬─────────┘
         │ Raw Transcript
         ▼
┌──────────────────┐
│  scispaCy NER    │  Extracts medications, dosages, vitals, diagnoses
└────────┬─────────┘
         │ Entities + Transcript
         ▼
┌──────────────────┐
│  Ollama LLM      │  Local Llama 3.2 — generates structured SOAP note
└────────┬─────────┘
         │
         ▼
📋 Structured SOAP Note (S / O / A / P)
```

## Quick Start

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) installed

### 1. Setup
```bash
bash scripts/setup.sh
```

### 2. (Optional) Train on medical data
```bash
bash scripts/run_training.sh
```

### 3. Launch demo
```bash
bash scripts/run_demo.sh
```

Then open **http://localhost:7860** in your browser.

## Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Install Ollama and pull model
# Download from https://ollama.ai, then:
ollama pull llama3.2

# Launch
python app.py
```

## Project Structure

```
speech_to_text/
├── app.py                    # Gradio web UI (main entry point)
├── requirements.txt          # Python dependencies
├── configs/
│   └── config.yaml           # Configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py           # End-to-end pipeline orchestrator
│   ├── transcriber.py        # Whisper ASR (with LoRA adapter support)
│   ├── medical_ner.py        # Medical named entity recognition
│   ├── soap_generator.py     # SOAP note generation via Ollama
│   ├── data_pipeline.py      # MTSamples download + synthetic audio generation
│   └── train.py              # Whisper LoRA fine-tuning
├── scripts/
│   ├── setup.sh              # One-time setup
│   ├── run_training.sh       # Training pipeline
│   └── run_demo.sh           # Launch demo
├── data/                     # Training data (generated)
├── models/                   # Fine-tuned model weights
└── readme.md
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ASR | OpenAI Whisper Small + LoRA (PEFT) |
| Medical NER | scispaCy (en_core_sci_md) |
| SOAP Generation | Ollama (Llama 3.2) — runs locally |
| Fine-tuning | PyTorch, HuggingFace Transformers, PEFT |
| Synthetic Data | Edge TTS + MTSamples dataset |
| UI | Gradio |
| Training Hardware | Apple M4 Air 16GB (MPS backend) |

## Demo Features

1. **Audio Tab**: Record from microphone or upload audio file → get SOAP note
2. **Text Tab**: Paste clinical dictation text directly → get SOAP note
3. **Architecture Tab**: Visual explanation of the system
4. **Sample Dictations**: Pre-loaded examples across specialties

## Privacy

All processing is local:
- Whisper runs on-device (MPS/CUDA/CPU)
- NER runs on-device (scispaCy)
- LLM runs on-device (Ollama)
- No API calls, no cloud services, no data exfiltration
