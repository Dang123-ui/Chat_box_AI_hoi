import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.text_utils import tokenize


def lexical_f1(answer, reference):
    answer_terms = tokenize(answer)
    ref_terms = tokenize(reference)
    if not answer_terms or not ref_terms:
        return 0.0
    answer_set = set(answer_terms)
    ref_set = set(ref_terms)
    overlap = len(answer_set & ref_set)
    precision = overlap / max(len(answer_set), 1)
    recall = overlap / max(len(ref_set), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def format_compliance(answer):
    required = ["câu trả lời", "giải thích", "lưu ý"]
    lowered = answer.lower()
    return sum(1 for marker in required if marker in lowered) / len(required)


def citation_accuracy(answer, expected_citations):
    if not expected_citations:
        return 1.0
    found = set(re.findall(r"QA\d{8}", answer))
    expected = set(expected_citations)
    return len(found & expected) / max(len(expected), 1)


def automatic_scorer(answer, reference_answer, context="", expected_citations=None):
    """Automatic evaluation score for reports, not PPO/RLHF training."""

    expected_citations = expected_citations or []
    qa_accuracy = lexical_f1(answer, reference_answer)
    faithfulness = lexical_f1(answer, context) if context else 0.5
    citation = citation_accuracy(answer, expected_citations)
    fmt = format_compliance(answer)
    hallucination_penalty = 0.15 if "chắc chắn" in answer.lower() and qa_accuracy < 0.2 else 0.0
    length_penalty = 0.05 if len(answer.split()) > 350 else 0.0
    score = (
        0.50 * qa_accuracy
        + 0.20 * faithfulness
        + 0.15 * citation
        + 0.10 * fmt
        + 0.05 * 0.5
        - hallucination_penalty
        - length_penalty
    )
    return max(0.0, min(1.0, score))
