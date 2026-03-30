"""
SOAP Note Generator using Ollama (local LLM).
Takes raw medical transcript + NER entities and generates structured SOAP notes.
All data stays local — no external API calls.
"""

import json
import ollama
from dataclasses import dataclass


SOAP_PROMPT = """You are a medical documentation assistant. Given a clinical transcript and extracted medical entities, generate a structured SOAP note.

SOAP Format:
- **S (Subjective):** Patient's reported symptoms, history, and complaints in their own words or as relayed by the clinician.
- **O (Objective):** Measurable/observable findings — vitals, lab results, imaging, physical exam findings.
- **A (Assessment):** Clinical interpretation, diagnosis, or differential diagnosis based on the subjective and objective data.
- **P (Plan):** Treatment plan — medications prescribed, procedures ordered, follow-ups, referrals.

Rules:
1. Use only information present in the transcript. Do NOT fabricate details.
2. If information for a section is not available, write "Not documented in this encounter."
3. Use professional medical language.
4. List medications with dosages when available.
5. Be concise but thorough.

---

**Transcript:**
{transcript}

**Extracted Entities:**
{entities}

---

Generate the SOAP note now. Use this exact format:

## SUBJECTIVE
[content]

## OBJECTIVE
[content]

## ASSESSMENT
[content]

## PLAN
[content]
"""


@dataclass
class SOAPNote:
    """Structured SOAP note."""
    subjective: str
    objective: str
    assessment: str
    plan: str
    raw_response: str = ""

    def to_text(self) -> str:
        return (
            f"## SUBJECTIVE\n{self.subjective}\n\n"
            f"## OBJECTIVE\n{self.objective}\n\n"
            f"## ASSESSMENT\n{self.assessment}\n\n"
            f"## PLAN\n{self.plan}"
        )

    def to_dict(self) -> dict:
        return {
            "subjective": self.subjective,
            "objective": self.objective,
            "assessment": self.assessment,
            "plan": self.plan,
        }


def parse_soap_response(response: str) -> SOAPNote:
    """Parse LLM response into structured SOAP note."""
    sections = {
        "subjective": "",
        "objective": "",
        "assessment": "",
        "plan": "",
    }

    current_section = None
    lines = response.split("\n")

    for line in lines:
        line_lower = line.lower().strip()

        if "subjective" in line_lower and (line_lower.startswith("#") or line_lower.startswith("**")):
            current_section = "subjective"
            continue
        elif "objective" in line_lower and (line_lower.startswith("#") or line_lower.startswith("**")):
            current_section = "objective"
            continue
        elif "assessment" in line_lower and (line_lower.startswith("#") or line_lower.startswith("**")):
            current_section = "assessment"
            continue
        elif "plan" in line_lower and (line_lower.startswith("#") or line_lower.startswith("**")):
            current_section = "plan"
            continue

        if current_section:
            sections[current_section] += line + "\n"

    return SOAPNote(
        subjective=sections["subjective"].strip() or "Not documented in this encounter.",
        objective=sections["objective"].strip() or "Not documented in this encounter.",
        assessment=sections["assessment"].strip() or "Not documented in this encounter.",
        plan=sections["plan"].strip() or "Not documented in this encounter.",
        raw_response=response,
    )


class SOAPGenerator:
    """Generate SOAP notes using Ollama local LLM."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.3,
    ):
        self.model = model
        self.temperature = temperature
        self.client = ollama.Client(host=base_url)

        # Verify Ollama is running and model is available
        try:
            models = self.client.list()
            available = [m.model for m in models.models]
            print(f"Ollama connected. Available models: {available}")

            # Check if our model is available (handle tag suffix)
            model_found = any(self.model in m for m in available)
            if not model_found:
                print(f"\nWARNING: Model '{self.model}' not found!")
                print(f"Pull it with: ollama pull {self.model}")
                print(f"Available models: {available}")
                if available:
                    # Fall back to first available model
                    self.model = available[0]
                    print(f"Falling back to: {self.model}")
        except Exception as e:
            print(f"\nERROR: Cannot connect to Ollama at {base_url}")
            print(f"Make sure Ollama is running: ollama serve")
            print(f"Then pull a model: ollama pull {self.model}")
            raise ConnectionError(f"Ollama not available: {e}")

    def generate(self, transcript: str, entities_summary: str = "") -> SOAPNote:
        """Generate a SOAP note from a medical transcript."""
        prompt = SOAP_PROMPT.format(
            transcript=transcript,
            entities=entities_summary or "No entities extracted.",
        )

        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a medical documentation assistant that generates accurate SOAP notes from clinical transcripts."
                },
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            options={
                "temperature": self.temperature,
                "num_predict": 1024,
            }
        )

        response_text = response.message.content
        return parse_soap_response(response_text)


if __name__ == "__main__":
    # Test with a sample transcript
    test_transcript = (
        "Patient is a 54-year-old male presenting with substernal chest pain "
        "radiating to the left arm. ECG shows ST elevation in leads V1 through V4. "
        "Blood pressure 150 over 90. Started on aspirin 325 milligrams, heparin drip, "
        "and scheduled for emergent cardiac catheterization."
    )

    test_entities = (
        "Medications: aspirin, heparin\n"
        "Dosages: 325 milligrams\n"
        "Vitals: Blood pressure 150 over 90\n"
        "Procedures: ECG, catheterization"
    )

    generator = SOAPGenerator()
    soap = generator.generate(test_transcript, test_entities)
    print(soap.to_text())
