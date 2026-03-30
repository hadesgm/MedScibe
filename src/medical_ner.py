"""
Medical Named Entity Recognition using scispaCy.
Extracts medications, dosages, diagnoses, procedures, and anatomy from transcripts.
"""

import spacy
import re
from dataclasses import dataclass, field


@dataclass
class MedicalEntities:
    """Structured medical entities extracted from text."""
    medications: list[str] = field(default_factory=list)
    dosages: list[str] = field(default_factory=list)
    diagnoses: list[str] = field(default_factory=list)
    procedures: list[str] = field(default_factory=list)
    anatomy: list[str] = field(default_factory=list)
    vitals: list[str] = field(default_factory=list)
    lab_values: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "medications": self.medications,
            "dosages": self.dosages,
            "diagnoses": self.diagnoses,
            "procedures": self.procedures,
            "anatomy": self.anatomy,
            "vitals": self.vitals,
            "lab_values": self.lab_values,
        }

    def summary(self) -> str:
        parts = []
        if self.medications:
            parts.append(f"Medications: {', '.join(self.medications)}")
        if self.dosages:
            parts.append(f"Dosages: {', '.join(self.dosages)}")
        if self.diagnoses:
            parts.append(f"Diagnoses: {', '.join(self.diagnoses)}")
        if self.procedures:
            parts.append(f"Procedures: {', '.join(self.procedures)}")
        if self.vitals:
            parts.append(f"Vitals: {', '.join(self.vitals)}")
        if self.lab_values:
            parts.append(f"Lab Values: {', '.join(self.lab_values)}")
        return "\n".join(parts) if parts else "No entities extracted."


# Common medication names for pattern matching
COMMON_MEDICATIONS = {
    "aspirin", "metformin", "lisinopril", "atorvastatin", "metoprolol",
    "amlodipine", "omeprazole", "levothyroxine", "sertraline", "gabapentin",
    "hydrochlorothiazide", "losartan", "furosemide", "prednisone", "albuterol",
    "insulin", "warfarin", "heparin", "amoxicillin", "azithromycin",
    "ciprofloxacin", "ibuprofen", "acetaminophen", "morphine", "fentanyl",
    "semaglutide", "clopidogrel", "pantoprazole", "enoxaparin", "vancomycin",
}

# Vital sign patterns
VITALS_PATTERNS = [
    r"blood pressure\s+\d+\s*(over|/)\s*\d+",
    r"BP\s+\d+\s*(over|/)\s*\d+",
    r"heart rate\s+\d+",
    r"HR\s+\d+",
    r"temperature\s+\d+\.?\d*",
    r"temp\s+\d+\.?\d*",
    r"oxygen saturation\s+\d+",
    r"O2 sat\s+\d+",
    r"SpO2\s+\d+",
    r"respiratory rate\s+\d+",
    r"GCS\s+\d+",
    r"Glasgow Coma Scale\s+\d+",
]

# Lab value patterns
LAB_PATTERNS = [
    r"hemoglobin A1c\s+(of\s+)?\d+\.?\d*\s*percent",
    r"A1c\s+(of\s+)?\d+\.?\d*",
    r"TSH\s+(level\s+)?(is\s+)?\d+\.?\d*",
    r"free T4\s+(is\s+)?\d+\.?\d*",
    r"white blood cell count\s+\d+[\d,]*",
    r"WBC\s+\d+[\d,]*",
    r"hemoglobin\s+\d+\.?\d*",
    r"creatinine\s+\d+\.?\d*",
    r"potassium\s+\d+\.?\d*",
    r"sodium\s+\d+",
    r"PHQ-9\s+score\s+(is\s+)?\d+",
]

# Dosage patterns
DOSAGE_PATTERNS = [
    r"\d+\s*(mg|milligrams?|mcg|micrograms?|ml|milliliters?|units?|grams?|g)\b",
    r"\d+\s*(mg|milligrams?)\s*(twice|once|three times)\s+daily",
]


class MedicalNER:
    """Extract medical entities from clinical text."""

    def __init__(self, model_name: str = "en_core_sci_md"):
        try:
            self.nlp = spacy.load(model_name)
            print(f"Loaded scispaCy model: {model_name}")
        except OSError:
            print(f"scispaCy model '{model_name}' not found. Using basic spaCy model.")
            print("For better results, install: pip install scispacy")
            print("And download: pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_md-0.5.3.tar.gz")
            self.nlp = spacy.load("en_core_web_sm")

    def extract(self, text: str) -> MedicalEntities:
        """Extract medical entities from text."""
        entities = MedicalEntities()
        doc = self.nlp(text)
        text_lower = text.lower()

        # Extract entities from spaCy NER
        for ent in doc.ents:
            ent_lower = ent.text.lower()
            # Classify entities
            if ent_lower in COMMON_MEDICATIONS or any(
                med in ent_lower for med in COMMON_MEDICATIONS
            ):
                entities.medications.append(ent.text)

        # Pattern-based extraction for medications
        for med in COMMON_MEDICATIONS:
            if med in text_lower and med.title() not in entities.medications and med not in entities.medications:
                # Find the actual case in text
                idx = text_lower.find(med)
                entities.medications.append(text[idx:idx+len(med)])

        # Extract vitals
        for pattern in VITALS_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                full_matches = re.finditer(pattern, text, re.IGNORECASE)
                for m in full_matches:
                    entities.vitals.append(m.group())

        # Extract lab values
        for pattern in LAB_PATTERNS:
            full_matches = re.finditer(pattern, text, re.IGNORECASE)
            for m in full_matches:
                entities.lab_values.append(m.group())

        # Extract dosages
        for pattern in DOSAGE_PATTERNS:
            full_matches = re.finditer(pattern, text, re.IGNORECASE)
            for m in full_matches:
                entities.dosages.append(m.group())

        # Extract procedures (common surgical/medical procedures)
        procedure_keywords = [
            "cholecystectomy", "appendectomy", "catheterization", "intubation",
            "myringotomy", "endoscopy", "colonoscopy", "biopsy", "MRI", "CT",
            "ECG", "EKG", "x-ray", "ultrasound", "chest tube", "surgery",
        ]
        for proc in procedure_keywords:
            if proc.lower() in text_lower:
                idx = text_lower.find(proc.lower())
                entities.procedures.append(text[idx:idx+len(proc)])

        # Deduplicate
        entities.medications = list(dict.fromkeys(entities.medications))
        entities.dosages = list(dict.fromkeys(entities.dosages))
        entities.vitals = list(dict.fromkeys(entities.vitals))
        entities.lab_values = list(dict.fromkeys(entities.lab_values))
        entities.procedures = list(dict.fromkeys(entities.procedures))

        return entities


if __name__ == "__main__":
    ner = MedicalNER()
    test_text = (
        "Patient is a 54-year-old male presenting with substernal chest pain "
        "radiating to the left arm. ECG shows ST elevation in leads V1 through V4. "
        "Blood pressure 150 over 90. Started on aspirin 325 milligrams, heparin drip, "
        "and scheduled for emergent cardiac catheterization."
    )
    entities = ner.extract(test_text)
    print(entities.summary())
