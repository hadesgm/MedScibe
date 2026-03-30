"""
End-to-end pipeline: Audio → Transcription → NER → SOAP Note
Ties all components together.
"""

import os
import numpy as np
from .transcriber import MedicalTranscriber
from .medical_ner import MedicalNER, MedicalEntities
from .soap_generator import SOAPGenerator, SOAPNote


class MedicalPipeline:
    """Complete pipeline: Speech → Transcript → NER → SOAP Note."""

    def __init__(
        self,
        whisper_size: str = "small",
        ollama_model: str = "qwen2.5:1.5b",
        ollama_url: str = "http://localhost:11434",
    ):
        print("=" * 60)
        print("Initializing MedScribe Pipeline")
        print("=" * 60)

        # Initialize components
        print("\n[1/3] Loading Whisper ASR...")
        self.transcriber = MedicalTranscriber(model_size=whisper_size)

        print("\n[2/3] Loading Medical NER...")
        self.ner = MedicalNER()

        print("\n[3/3] Connecting to Ollama LLM...")
        self.soap_generator = SOAPGenerator(
            model=ollama_model,
            base_url=ollama_url,
        )

        print("\n" + "=" * 60)
        print("Pipeline ready!")
        print("=" * 60)

    def process_audio_file(self, audio_path: str) -> dict:
        """Process an audio file through the full pipeline."""
        print("\nTranscribing audio...")
        transcript = self.transcriber.transcribe_audio(audio_path)
        print(f"Transcript: {transcript[:100]}...")

        return self._process_transcript(transcript)

    def process_audio_array(self, audio_array: np.ndarray, sample_rate: int = 16000) -> dict:
        """Process audio from numpy array (microphone input)."""
        print("\nTranscribing audio...")
        transcript = self.transcriber.transcribe_numpy(audio_array, sample_rate)
        print(f"Transcript: {transcript[:100]}...")

        return self._process_transcript(transcript)

    def _process_transcript(self, transcript: str) -> dict:
        """Process a transcript through NER and SOAP generation."""
        print("Extracting medical entities...")
        entities = self.ner.extract(transcript)
        entities_summary = entities.summary()
        print(f"Entities: {entities_summary[:100]}...")

        print("Generating SOAP note...")
        soap = self.soap_generator.generate(transcript, entities_summary)

        return {
            "transcript": transcript,
            "entities": entities.to_dict(),
            "entities_summary": entities_summary,
            "soap_note": soap.to_text(),
            "soap_dict": soap.to_dict(),
        }

    def transcribe_only(self, audio_path: str) -> str:
        """Just transcribe, no NER or SOAP."""
        return self.transcriber.transcribe_audio(audio_path)
