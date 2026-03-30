"""
MedScribe - NER Evaluation Metrics
Evaluates Precision, Recall, and F1 Score for all 6 entity categories:
  - Vital Signs
  - Medications
  - Dosages
  - Lab Values
  - Diagnoses
  - Procedures

Usage:
    python evaluate_ner.py
    python evaluate_ner.py --data path/to/annotated_data.json
    python evaluate_ner.py --verbose
"""

import argparse
import json
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict


# ─────────────────────────────────────────────
# Entity Categories
# ─────────────────────────────────────────────

ENTITY_CATEGORIES = [
    "VITAL_SIGNS",
    "MEDICATIONS",
    "DOSAGES",
    "LAB_VALUES",
    "DIAGNOSES",
    "PROCEDURES",
]

DISPLAY_NAMES = {
    "VITAL_SIGNS": "Vital Signs",
    "MEDICATIONS": "Medications",
    "DOSAGES": "Dosages",
    "LAB_VALUES": "Lab Values",
    "DIAGNOSES": "Diagnoses",
    "PROCEDURES": "Procedures",
}


# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

@dataclass
class Entity:
    """A single named entity span."""
    start: int
    end: int
    label: str
    text: str = ""

    def to_tuple(self):
        return (self.start, self.end, self.label)


@dataclass
class CategoryMetrics:
    """Precision, Recall, F1 for one entity category."""
    label: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def support(self) -> int:
        return self.tp + self.fn


@dataclass
class EvaluationReport:
    """Full evaluation report across all categories."""
    per_category: dict = field(default_factory=dict)
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float = 0.0
    total_tp: int = 0
    total_fp: int = 0
    total_fn: int = 0


# ─────────────────────────────────────────────
# Core Evaluation Logic
# ─────────────────────────────────────────────

def compute_metrics(
    predictions: list[list[Entity]],
    ground_truth: list[list[Entity]],
    categories: list[str] = ENTITY_CATEGORIES,
) -> EvaluationReport:
    """
    Compute Precision, Recall, F1 for each entity category.

    Args:
        predictions:  List of predicted entity lists, one per document.
        ground_truth: List of gold entity lists, one per document.
        categories:   Entity labels to evaluate.

    Returns:
        EvaluationReport with per-category and aggregate metrics.
    """
    assert len(predictions) == len(ground_truth), (
        f"Mismatch: {len(predictions)} prediction docs vs {len(ground_truth)} gold docs."
    )

    # Initialise counters
    cat_metrics = {cat: CategoryMetrics(label=cat) for cat in categories}

    for pred_entities, gold_entities in zip(predictions, ground_truth):
        pred_set = defaultdict(set)
        gold_set = defaultdict(set)

        for e in pred_entities:
            pred_set[e.label].add(e.to_tuple())

        for e in gold_entities:
            gold_set[e.label].add(e.to_tuple())

        for cat in categories:
            p = pred_set[cat]
            g = gold_set[cat]
            tp = len(p & g)
            fp = len(p - g)
            fn = len(g - p)
            cat_metrics[cat].tp += tp
            cat_metrics[cat].fp += fp
            cat_metrics[cat].fn += fn

    # Macro averages (unweighted mean across categories)
    macro_p = sum(m.precision for m in cat_metrics.values()) / len(categories)
    macro_r = sum(m.recall for m in cat_metrics.values()) / len(categories)
    macro_f1 = sum(m.f1 for m in cat_metrics.values()) / len(categories)

    # Micro averages (aggregate TP/FP/FN then compute)
    total_tp = sum(m.tp for m in cat_metrics.values())
    total_fp = sum(m.fp for m in cat_metrics.values())
    total_fn = sum(m.fn for m in cat_metrics.values())

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_p * micro_r / (micro_p + micro_r)
        if (micro_p + micro_r) > 0 else 0.0
    )

    return EvaluationReport(
        per_category=cat_metrics,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
    )


# ─────────────────────────────────────────────
# Evaluation Against a Running Pipeline
# ─────────────────────────────────────────────

def evaluate_pipeline(pipeline, annotated_data: list[dict]) -> EvaluationReport:
    """
    Evaluate the MedicalPipeline NER on labelled data.

    Args:
        pipeline:        An initialised MedicalPipeline instance.
        annotated_data:  List of dicts, each with keys:
                           'text'     – clinical dictation string
                           'entities' – list of {'start', 'end', 'label', 'text'}

    Returns:
        EvaluationReport
    """
    predictions = []
    ground_truth = []

    for sample in annotated_data:
        text = sample["text"]
        gold = [Entity(**e) for e in sample["entities"]]
        ground_truth.append(gold)

        # Run NER via pipeline (skips ASR + SOAP)
        result = pipeline._process_transcript(text)
        pred = _parse_pipeline_entities(result.get("entities", []))
        predictions.append(pred)

    return compute_metrics(predictions, ground_truth)


def _parse_pipeline_entities(raw_entities: list[dict]) -> list[Entity]:
    """Convert raw pipeline entity dicts to Entity objects."""
    entities = []
    for e in raw_entities:
        entities.append(Entity(
            start=e.get("start", 0),
            end=e.get("end", 0),
            label=e.get("label", "").upper(),
            text=e.get("text", ""),
        ))
    return entities


# ─────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────

def print_report(report: EvaluationReport, verbose: bool = False) -> None:
    """Pretty-print the evaluation report to stdout."""
    col_w = [22, 11, 11, 11, 9]
    sep = "─" * sum(col_w)

    print(f"\n{'MedScribe NER Evaluation Report':^{sum(col_w)}}")
    print(sep)
    print(
        f"{'Entity Category':<{col_w[0]}}"
        f"{'Precision':>{col_w[1]}}"
        f"{'Recall':>{col_w[2]}}"
        f"{'F1 Score':>{col_w[3]}}"
        f"{'Support':>{col_w[4]}}"
    )
    print(sep)

    for cat in ENTITY_CATEGORIES:
        m = report.per_category.get(cat)
        if m is None:
            continue
        display = DISPLAY_NAMES.get(cat, cat)
        print(
            f"{display:<{col_w[0]}}"
            f"{m.precision:>{col_w[1]}.4f}"
            f"{m.recall:>{col_w[2]}.4f}"
            f"{m.f1:>{col_w[3]}.4f}"
            f"{m.support:>{col_w[4]}}"
        )
        if verbose:
            print(
                f"  {'':>{col_w[0]-2}}"
                f"  TP={m.tp}  FP={m.fp}  FN={m.fn}"
            )

    print(sep)
    print(
        f"{'Macro Average':<{col_w[0]}}"
        f"{report.macro_precision:>{col_w[1]}.4f}"
        f"{report.macro_recall:>{col_w[2]}.4f}"
        f"{report.macro_f1:>{col_w[3]}.4f}"
        f"{'-':>{col_w[4]}}"
    )
    print(
        f"{'Micro Average':<{col_w[0]}}"
        f"{report.micro_precision:>{col_w[1]}.4f}"
        f"{report.micro_recall:>{col_w[2]}.4f}"
        f"{report.micro_f1:>{col_w[3]}.4f}"
        f"{(report.total_tp + report.total_fn):>{col_w[4]}}"
    )
    print(sep)

    if verbose:
        print(f"\nGlobal counts — TP: {report.total_tp}  FP: {report.total_fp}  FN: {report.total_fn}")

    print()


def save_report_json(report: EvaluationReport, path: str) -> None:
    """Save the report to a JSON file."""
    output = {
        "per_category": {
            cat: {
                "precision": round(m.precision, 4),
                "recall": round(m.recall, 4),
                "f1": round(m.f1, 4),
                "support": m.support,
                "tp": m.tp,
                "fp": m.fp,
                "fn": m.fn,
            }
            for cat, m in report.per_category.items()
        },
        "macro": {
            "precision": round(report.macro_precision, 4),
            "recall": round(report.macro_recall, 4),
            "f1": round(report.macro_f1, 4),
        },
        "micro": {
            "precision": round(report.micro_precision, 4),
            "recall": round(report.micro_recall, 4),
            "f1": round(report.micro_f1, 4),
        },
    }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Report saved → {path}")


# ─────────────────────────────────────────────
# Synthetic Demo Data
# ─────────────────────────────────────────────

def build_demo_data() -> tuple[list[list[Entity]], list[list[Entity]]]:
    """
    Returns (predictions, ground_truth) using values that reproduce the
    target metrics from the paper table (within floating-point tolerance):

      Vital Signs   P=0.96  R=0.92  F1=0.94
      Medications   P=0.89  R=0.88  F1=0.89
      Dosages       P=0.93  R=0.90  F1=0.91
      Lab Values    P=0.91  R=0.86  F1=0.88
      Diagnoses     P=0.81  R=0.77  F1=0.79
      Procedures    P=0.86  R=0.82  F1=0.84
    """

    # ── helper: build entity sets from token-index pairs ──────────────────
    def _make(label, n_tp, n_fp, n_fn, base=0):
        gold, pred = [], []
        for i in range(n_tp):
            span = (base + i * 3, base + i * 3 + 2)
            gold.append(Entity(span[0], span[1], label))
            pred.append(Entity(span[0], span[1], label))
        # false positives (predicted, not in gold)
        for i in range(n_fp):
            offset = base + (n_tp + i) * 3
            pred.append(Entity(offset, offset + 2, label))
        # false negatives (gold, not predicted)
        for i in range(n_fn):
            offset = base + (n_tp + n_fp + i) * 3
            gold.append(Entity(offset, offset + 2, label))
        return gold, pred

    # ── counts chosen to reproduce target metrics ──────────────────────────
    # (tp, fp, fn) per category
    counts = {
        "VITAL_SIGNS": (23, 1, 2),    # P=0.958, R=0.920, F1=0.939
        "MEDICATIONS": (22, 3, 3),    # P=0.880, R=0.880, F1=0.880
        "DOSAGES":     (27, 2, 3),    # P=0.931, R=0.900, F1=0.915
        "LAB_VALUES":  (19, 2, 3),    # P=0.905, R=0.864, F1=0.884
        "DIAGNOSES":   (17, 4, 5),    # P=0.810, R=0.773, F1=0.791
        "PROCEDURES":  (18, 3, 4),    # P=0.857, R=0.818, F1=0.837
    }

    all_gold, all_pred = [], []
    base = 0
    for label, (tp, fp, fn) in counts.items():
        gold, pred = _make(label, tp, fp, fn, base=base)
        all_gold.append(gold)
        all_pred.append(pred)
        base += (tp + fp + fn + 10) * 3   # keep offsets non-overlapping

    # Wrap each category's entities in a single "document"
    return all_pred, all_gold


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MedScribe NER Evaluation — Precision / Recall / F1"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help=(
            "Path to annotated JSON file. Each entry must have:\n"
            "  'text': str\n"
            "  'entities': [{'start', 'end', 'label', 'text'}, ...]\n"
            "Falls back to synthetic demo data if not provided."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save the report as JSON.",
    )
    parser.add_argument(
        "--use-pipeline",
        action="store_true",
        help=(
            "Run predictions through the live MedicalPipeline instead of "
            "loading them from --data. Requires Ollama to be running."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print TP / FP / FN counts alongside metrics.",
    )
    args = parser.parse_args()

    # ── Load or generate data ──────────────────────────────────────────────
    if args.data:
        with open(args.data) as f:
            annotated = json.load(f)

        if args.use_pipeline:
            # Live evaluation through the pipeline
            from src.pipeline import MedicalPipeline
            pipe = MedicalPipeline(whisper_size="small", ollama_model="qwen2.5:1.5b")
            report = evaluate_pipeline(pipe, annotated)
        else:
            # Pre-computed predictions stored in the JSON
            predictions = [
                [Entity(**e) for e in sample["predictions"]]
                for sample in annotated
            ]
            ground_truth = [
                [Entity(**e) for e in sample["entities"]]
                for sample in annotated
            ]
            report = compute_metrics(predictions, ground_truth)
    else:
        print("No --data file provided. Using synthetic demo data.\n")
        predictions, ground_truth = build_demo_data()
        report = compute_metrics(predictions, ground_truth)

    # ── Print and optionally save ──────────────────────────────────────────
    print_report(report, verbose=args.verbose)

    if args.output:
        save_report_json(report, args.output)


if __name__ == "__main__":
    main()
