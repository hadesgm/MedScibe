"""
Medical Speech Transcriber using openai-whisper (lightweight).
"""

import os
import whisper
import numpy as np
import librosa


class MedicalTranscriber:
    """Transcribe medical audio using Whisper."""

    def __init__(self, model_size: str = "small", **kwargs):
        print(f"Loading Whisper {model_size}...")
        self.model = whisper.load_model(model_size)
        print("Whisper loaded.")

    def transcribe_audio(self, audio_path: str) -> str:
        """Transcribe an audio file."""
        result = self.model.transcribe(audio_path, language="en", fp16=False)
        return result["text"].strip()

    def transcribe_numpy(self, audio_array: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe from numpy array (microphone input)."""
        # Resample if needed
        if sample_rate != 16000:
            audio_array = librosa.resample(
                audio_array.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=16000,
            )

        # Ensure mono
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=0)

        # Whisper expects float32 numpy array
        audio_array = audio_array.astype(np.float32)

        # Pad/trim to 30 seconds as whisper expects
        audio_array = whisper.pad_or_trim(audio_array)

        # Make log-Mel spectrogram
        mel = whisper.log_mel_spectrogram(audio_array).to(self.model.device)

        # Decode
        options = whisper.DecodingOptions(language="en", fp16=False)
        result = whisper.decode(self.model, mel, options)

        return result.text.strip()


if __name__ == "__main__":
    transcriber = MedicalTranscriber()
    print("Transcriber loaded successfully!")
