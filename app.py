"""
MedScribe - Medical Speech-to-Text SOAP Note Generator
Gradio Web UI for demo.

Usage: python app.py
"""

import os
import sys
import gradio as gr
import numpy as np
import tempfile
import soundfile as sf

from src.pipeline import MedicalPipeline


# Initialize pipeline
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        ollama_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
        pipeline = MedicalPipeline(
            whisper_size="small",
            ollama_model=ollama_model,
        )
    return pipeline


def process_audio(audio):
    """Process audio input (file upload or microphone recording)."""
    if audio is None:
        return "No audio provided.", "No audio provided.", "No audio provided."

    try:
        pipe = get_pipeline()

        # Handle Gradio audio input format
        if isinstance(audio, tuple):
            # Microphone input: (sample_rate, numpy_array)
            sample_rate, audio_data = audio
            audio_data = audio_data.astype(np.float32)

            # Normalize if int16
            if audio_data.max() > 1.0:
                audio_data = audio_data / np.abs(audio_data).max()

            # Save to temp file for processing
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, audio_data, sample_rate)
                temp_path = f.name

            result = pipe.process_audio_file(temp_path)
            os.unlink(temp_path)

        elif isinstance(audio, str):
            # File upload: path string
            result = pipe.process_audio_file(audio)
        else:
            return "Unsupported audio format.", "", ""

        transcript = result["transcript"]
        entities = result["entities_summary"]
        soap = result["soap_note"]

        return transcript, entities, soap

    except ConnectionError:
        return (
            "ERROR: Cannot connect to Ollama. Please ensure Ollama is running:\n"
            "1. Install Ollama: https://ollama.ai\n"
            "2. Run: ollama serve\n"
            "3. Pull model: ollama pull qwen2.5:7b\n"
            "4. Restart this app",
            "",
            ""
        )
    except Exception as e:
        return f"Error: {str(e)}", "", ""


def process_text_input(text):
    """Process direct text input (skip ASR, go straight to NER + SOAP)."""
    if not text or not text.strip():
        return "No text provided.", "No text provided."

    try:
        pipe = get_pipeline()
        result = pipe._process_transcript(text.strip())
        return result["entities_summary"], result["soap_note"]

    except ConnectionError:
        return (
            "ERROR: Cannot connect to Ollama.",
            "Please ensure Ollama is running: ollama serve"
        )
    except Exception as e:
        return f"Error: {str(e)}", ""


# Sample medical dictations for demo
EXAMPLES = [
    "Patient is a 54-year-old male presenting with substernal chest pain radiating to the left arm. ECG shows ST elevation in leads V1 through V4. Blood pressure 150 over 90. Started on aspirin 325 milligrams, heparin drip, and scheduled for emergent cardiac catheterization.",
    "45-year-old female presents with a two-week history of progressive fatigue, weight gain of 10 pounds, and cold intolerance. TSH level is 12.5, free T4 is 0.4. Starting levothyroxine 50 micrograms daily. Recheck thyroid function in 6 weeks.",
    "7-year-old male brought in by mother for recurrent ear infections. Third episode in 4 months. Otoscopy reveals bilateral middle ear effusion with retracted tympanic membranes. Audiogram shows mild conductive hearing loss. Recommending bilateral myringotomy with tube placement.",
    "35-year-old female presenting with acute onset right lower quadrant pain, nausea, and low-grade fever. White blood cell count 14,000. CT abdomen shows dilated appendix measuring 11 millimeters with periappendiceal fat stranding. Diagnosis acute appendicitis. Consult surgery for appendectomy.",
    "62-year-old male with type 2 diabetes and hemoglobin A1c of 9.2 percent. Currently on metformin 1000 milligrams twice daily. Adding semaglutide 0.25 milligrams subcutaneous weekly, titrate to 0.5 milligrams after 4 weeks. Diabetic foot exam normal. Ophthalmology referral for retinal screening.",
]


def build_ui():
    """Build the Gradio interface."""

    with gr.Blocks(
        title="MedScribe - Medical SOAP Note Generator",
    ) as demo:

        gr.Markdown(
            """
            # MedScribe
            ### Medical Speech-to-Text SOAP Note Generator
            *Speak or type a clinical dictation → Get a structured SOAP note*

            **Pipeline:** Speech → Whisper ASR → Medical NER → SOAP Generation (Ollama LLM)

            **Privacy:** All processing happens locally. No data leaves your machine.
            """,
        )

        with gr.Tabs():
            # Tab 1: Audio Input (main demo)
            with gr.TabItem("Audio Input", id=0):
                gr.Markdown("**Record from your microphone or upload an audio file.**")

                with gr.Row():
                    audio_input = gr.Audio(
                        sources=["microphone", "upload"],
                        type="numpy",
                        label="Medical Dictation Audio",
                    )

                audio_btn = gr.Button("Generate SOAP Note", variant="primary", size="lg")

                with gr.Row():
                    with gr.Column():
                        transcript_output = gr.Textbox(
                            label="Transcript (Whisper ASR)",
                            lines=6,
                        )
                    with gr.Column():
                        entities_output = gr.Textbox(
                            label="Extracted Medical Entities (NER)",
                            lines=6,
                        )

                soap_output = gr.Markdown(
                    label="SOAP Note",
                    value="*SOAP note will appear here...*",
                )

                audio_btn.click(
                    fn=process_audio,
                    inputs=[audio_input],
                    outputs=[transcript_output, entities_output, soap_output],
                )

            # Tab 2: Text Input (for quick demo without mic)
            with gr.TabItem("Text Input", id=1):
                gr.Markdown("**Paste or type a clinical dictation directly.** (Skips the ASR step)")

                text_input = gr.Textbox(
                    label="Clinical Dictation Text",
                    placeholder="Type or paste a medical dictation here...",
                    lines=5,
                )

                text_btn = gr.Button("Generate SOAP Note", variant="primary", size="lg")

                with gr.Row():
                    text_entities_output = gr.Textbox(
                        label="Extracted Medical Entities (NER)",
                        lines=6,
                    )

                text_soap_output = gr.Markdown(
                    label="SOAP Note",
                    value="*SOAP note will appear here...*",
                )

                text_btn.click(
                    fn=process_text_input,
                    inputs=[text_input],
                    outputs=[text_entities_output, text_soap_output],
                )

                gr.Markdown("### Sample Dictations (click to use)")
                gr.Examples(
                    examples=[[ex] for ex in EXAMPLES],
                    inputs=[text_input],
                    label="",
                )

            # Tab 3: About / Architecture
            with gr.TabItem("Architecture", id=2):
                gr.Markdown(
                    """
                    ## System Architecture

                    ```
                    Audio Input (Microphone / File)
                            |
                            v
                    +---------------------+
                    |   Whisper Small ASR  |  <- Fine-tuned with LoRA on medical audio
                    +----------+----------+
                               | Raw Transcript
                               v
                    +---------------------+
                    |   Medical NER       |  <- spaCy + regex patterns
                    |   Entity Extraction |     Medications, Dosages, Vitals,
                    |                     |     Diagnoses, Procedures, Lab Values
                    +----------+----------+
                               | Entities + Transcript
                               v
                    +---------------------+
                    |   Ollama LLM        |  <- Local LLM (qwen2.5:7b)
                    |   SOAP Generation   |     All data stays on-device
                    +----------+----------+
                               |
                               v
                    +---------------------+
                    |   Structured SOAP   |
                    |   Note Output       |
                    |   S / O / A / P     |
                    +---------------------+
                    ```

                    ## Key Features
                    - **Privacy-first**: All processing runs locally via Ollama. No data leaves the machine.
                    - **Fine-tuned ASR**: Whisper Small fine-tuned with LoRA on medical terminology.
                    - **Medical NER**: Extracts medications, dosages, vitals, labs, procedures, diagnoses.
                    - **Cross-platform**: Works on macOS (MPS), Windows (CUDA), and Linux.
                    - **Real-time**: Speak into your microphone and get a SOAP note in seconds.

                    ## Tech Stack
                    | Component | Technology |
                    |---|---|
                    | ASR | OpenAI Whisper Small + LoRA (PEFT) |
                    | NER | spaCy + custom medical regex |
                    | LLM | Ollama (qwen2.5:7b) - local |
                    | Training | PyTorch + HuggingFace Transformers |
                    | UI | Gradio |
                    | Audio | librosa, soundfile |
                    """
                )

        gr.Markdown(
            """
            ---
            *MedScribe - Master's Project | Medical Speech-to-Text SOAP Note Generator*
            """,
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=8080,
        share=True,
        show_error=True,
    )
