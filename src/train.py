"""
Fine-tune Whisper Small on medical audio using LoRA (PEFT).
Optimized for MacBook M4 Air 16GB RAM with MPS backend.
"""

import os
import json
import torch
import librosa
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
import numpy as np


@dataclass
class MedicalAudioDataset(Dataset):
    """Dataset for medical audio transcription pairs."""

    metadata: list[dict]
    processor: WhisperProcessor
    max_length: int = 480000  # 30 seconds at 16kHz

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        audio_path = item["audio_path"]
        text = item["text"]

        # Load and resample audio to 16kHz using librosa (no FFmpeg needed)
        waveform, _ = librosa.load(audio_path, sr=16000, mono=True)

        # Truncate if too long
        if len(waveform) > self.max_length:
            waveform = waveform[:self.max_length]

        # Process audio
        input_features = self.processor(
            waveform,
            sampling_rate=16000,
            return_tensors="np"
        ).input_features[0]

        # Process text labels
        labels = self.processor.tokenizer(
            text,
            return_tensors="np",
            padding=False,
            truncation=True,
            max_length=448
        ).input_ids[0]

        return {
            "input_features": input_features,
            "labels": labels,
        }


@dataclass
class DataCollator:
    """Custom data collator for Whisper fine-tuning."""

    processor: WhisperProcessor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [f["labels"] for f in features]
        labels_batch = self.processor.tokenizer.pad(
            {"input_ids": label_features},
            return_tensors="pt",
            padding=True,
        )

        labels = labels_batch["input_ids"]
        # Replace padding token id with -100 so it's ignored in loss
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        batch["labels"] = labels
        return batch


def get_device():
    """Get best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_metadata(metadata_path: str, train_split: float = 0.85):
    """Load and split metadata into train/eval sets."""
    with open(metadata_path) as f:
        metadata = json.load(f)

    # Filter out entries where audio file doesn't exist
    metadata = [m for m in metadata if os.path.exists(m["audio_path"])]

    # Split
    split_idx = int(len(metadata) * train_split)
    np.random.seed(42)
    np.random.shuffle(metadata)

    return metadata[:split_idx], metadata[split_idx:]


def train(
    metadata_path: str = "./data/processed/metadata.json",
    output_dir: str = "./models/whisper-medical",
    num_epochs: int = 1,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
):
    """Fine-tune Whisper Small with LoRA on medical audio."""

    device = get_device()
    print(f"Using device: {device}")

    # Load processor and model
    print("Loading Whisper Small...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

    # Configure LoRA
    print("Applying LoRA adapters...")
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load data
    print("Loading dataset...")
    train_metadata, eval_metadata = load_metadata(metadata_path)
    print(f"Train samples: {len(train_metadata)}, Eval samples: {len(eval_metadata)}")

    train_dataset = MedicalAudioDataset(train_metadata, processor)
    eval_dataset = MedicalAudioDataset(eval_metadata, processor)

    data_collator = DataCollator(processor=processor)

    # Training arguments optimized for M4 Air 16GB
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=50,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="no",
        save_strategy="no",
        predict_with_generate=False,
        fp16=False,  # MPS doesn't support fp16 training well
        dataloader_num_workers=0,  # Safer on macOS
        remove_unused_columns=False,
        report_to="none",
    )

    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )

    # Train
    print("\nStarting fine-tuning...")
    print(f"Epochs: {num_epochs}")
    print(f"Effective batch size: {batch_size * gradient_accumulation_steps}")
    print(f"LoRA rank: {lora_r}, alpha: {lora_alpha}")

    trainer.train()

    # Save the LoRA adapter weights
    adapter_dir = os.path.join(output_dir, "lora-adapter")
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    print(f"\nModel saved to {adapter_dir}")

    return adapter_dir


if __name__ == "__main__":
    train()
