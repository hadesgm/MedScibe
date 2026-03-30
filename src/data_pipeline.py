"""
Data Pipeline: Download MTSamples and generate synthetic medical audio using Edge TTS.
"""

import os
import asyncio
import pandas as pd
import edge_tts
import json
import random
from pathlib import Path
from tqdm import tqdm


# MTSamples dataset - publicly available medical transcription samples
MTSAMPLES_URL = "https://raw.githubusercontent.com/socd06/medical-nlp/master/data/mtsamples.csv"

# Medical dictation templates for additional synthetic data
MEDICAL_TEMPLATES = [
    {
        "text": "Patient is a 54-year-old male presenting with substernal chest pain radiating to the left arm. "
                "ECG shows ST elevation in leads V1 through V4. Started on aspirin 325 milligrams, heparin drip, "
                "and scheduled for emergent cardiac catheterization.",
        "specialty": "Cardiovascular"
    },
    {
        "text": "45-year-old female presents with a two-week history of progressive fatigue, weight gain of 10 pounds, "
                "and cold intolerance. TSH level is 12.5, free T4 is 0.4. Starting levothyroxine 50 micrograms daily. "
                "Recheck thyroid function in 6 weeks.",
        "specialty": "Endocrinology"
    },
    {
        "text": "CT abdomen with contrast shows a 3.2 centimeter hypodense lesion in segment 6 of the liver, "
                "suspicious for hepatocellular carcinoma. No evidence of portal vein thrombosis. "
                "Recommend MRI with hepatobiliary contrast for further characterization.",
        "specialty": "Radiology"
    },
    {
        "text": "28-year-old female, motor vehicle collision, Glasgow Coma Scale 12, bilateral pneumothorax, "
                "chest tubes placed bilaterally, intubated in the field. Blood pressure 90 over 60, "
                "two large bore IVs with normal saline wide open. Massive transfusion protocol activated.",
        "specialty": "Emergency Medicine"
    },
    {
        "text": "Patient reports worsening insomnia and anhedonia over the past two weeks. Denies suicidal ideation. "
                "PHQ-9 score is 18, indicating severe depression. Increased sertraline from 50 milligrams to "
                "100 milligrams daily. Referral to cognitive behavioral therapy. Follow up in two weeks.",
        "specialty": "Psychiatry"
    },
    {
        "text": "Laparoscopic cholecystectomy performed under general anesthesia. Critical view of safety achieved. "
                "Cystic duct and cystic artery identified, clipped, and divided. Gallbladder removed from liver bed "
                "using electrocautery. Specimen sent to pathology. Estimated blood loss 20 milliliters.",
        "specialty": "Surgery"
    },
    {
        "text": "7-year-old male brought in by mother for recurrent ear infections. Third episode in 4 months. "
                "Otoscopy reveals bilateral middle ear effusion with retracted tympanic membranes. "
                "Audiogram shows mild conductive hearing loss. Recommending bilateral myringotomy with tube placement.",
        "specialty": "Pediatrics"
    },
    {
        "text": "62-year-old male with type 2 diabetes and hemoglobin A1c of 9.2 percent. Currently on metformin "
                "1000 milligrams twice daily. Adding semaglutide 0.25 milligrams subcutaneous weekly, titrate to "
                "0.5 milligrams after 4 weeks. Diabetic foot exam normal. Ophthalmology referral for retinal screening.",
        "specialty": "Endocrinology"
    },
    {
        "text": "MRI brain with and without contrast demonstrates a 2.1 centimeter enhancing mass in the right "
                "temporal lobe with surrounding vasogenic edema. Midline shift of 3 millimeters to the left. "
                "Findings concerning for high-grade glioma. Neurosurgery consultation recommended.",
        "specialty": "Radiology"
    },
    {
        "text": "35-year-old female presenting with acute onset right lower quadrant pain, nausea, and low-grade fever. "
                "White blood cell count 14,000. CT abdomen shows dilated appendix measuring 11 millimeters with "
                "periappendiceal fat stranding. Diagnosis acute appendicitis. Consult surgery for appendectomy.",
        "specialty": "Emergency Medicine"
    },
]

# Different TTS voices for variety in training data
TTS_VOICES = [
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
    "en-AU-WilliamNeural",
]


def download_mtsamples(output_path: str = "./data/mtsamples.csv") -> pd.DataFrame:
    """Download MTSamples dataset."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if os.path.exists(output_path):
        print(f"MTSamples already exists at {output_path}")
        return pd.read_csv(output_path)

    print("Downloading MTSamples dataset...")
    df = pd.read_csv(MTSAMPLES_URL)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} samples to {output_path}")
    return df


def prepare_mtsamples(df: pd.DataFrame, max_samples: int = 500) -> list[dict]:
    """Clean and prepare MTSamples for audio generation."""
    # Filter for samples with transcription text
    df = df.dropna(subset=["transcription"])
    df = df[df["transcription"].str.len() > 50]
    df = df[df["transcription"].str.len() < 2000]  # Keep manageable length

    samples = []
    for _, row in df.head(max_samples).iterrows():
        text = str(row["transcription"]).strip()
        # Clean up the text
        text = text.replace("\n", " ").replace("  ", " ")
        samples.append({
            "text": text,
            "specialty": str(row.get("medical_specialty", "General")),
            "source": "mtsamples"
        })

    return samples


async def generate_audio_for_text(
    text: str,
    output_path: str,
    voice: str = "en-US-GuyNeural",
    rate: str = "-10%"
) -> bool:
    """Generate audio from text using Edge TTS."""
    try:
        communicate = edge_tts.Communicate(text, voice, rate=rate)
        await communicate.save(output_path)
        return True
    except Exception as e:
        print(f"Error generating audio: {e}")
        return False


async def generate_synthetic_dataset(
    samples: list[dict],
    output_dir: str = "./data/audio",
    metadata_path: str = "./data/processed/metadata.json"
) -> list[dict]:
    """Generate synthetic audio dataset from text samples."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)

    metadata = []

    # Add our curated medical templates first
    all_samples = MEDICAL_TEMPLATES + samples

    print(f"Generating audio for {len(all_samples)} samples...")

    for i, sample in enumerate(tqdm(all_samples)):
        voice = random.choice(TTS_VOICES)
        rate = random.choice(["-15%", "-10%", "-5%", "+0%"])
        audio_path = os.path.join(output_dir, f"sample_{i:04d}.mp3")

        if os.path.exists(audio_path):
            metadata.append({
                "audio_path": audio_path,
                "text": sample["text"],
                "specialty": sample.get("specialty", "General"),
                "voice": voice,
                "source": sample.get("source", "template")
            })
            continue

        success = await generate_audio_for_text(
            text=sample["text"],
            output_path=audio_path,
            voice=voice,
            rate=rate
        )

        if success:
            metadata.append({
                "audio_path": audio_path,
                "text": sample["text"],
                "specialty": sample.get("specialty", "General"),
                "voice": voice,
                "source": sample.get("source", "template")
            })

    # Save metadata
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Generated {len(metadata)} audio samples")
    print(f"Metadata saved to {metadata_path}")
    return metadata


def run_pipeline(max_samples: int = 500):
    """Run the full data pipeline."""
    # Step 1: Download MTSamples
    df = download_mtsamples()

    # Step 2: Prepare samples
    samples = prepare_mtsamples(df, max_samples=max_samples)
    print(f"Prepared {len(samples)} text samples from MTSamples")

    # Step 3: Generate synthetic audio
    metadata = asyncio.run(generate_synthetic_dataset(samples))

    print(f"\nPipeline complete!")
    print(f"Total samples: {len(metadata)}")
    print(f"Audio files: ./data/audio/")
    print(f"Metadata: ./data/processed/metadata.json")

    return metadata


if __name__ == "__main__":
    run_pipeline(max_samples=100)  # Start with 100 for quick testing
