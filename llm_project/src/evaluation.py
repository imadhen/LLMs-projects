"""Transparent starter metrics for task quality, groundedness, robustness, and speed."""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import Callable, Iterable, Sequence
from difflib import SequenceMatcher
from typing import Any


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.casefold()))


def task_accuracy(references: Sequence[str], predictions: Sequence[str]) -> float:
    """Return normalized exact-match accuracy, or 0.0 for an empty dataset."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length")
    if not references:
        return 0.0
    matches = sum(_normalize(ref) == _normalize(pred) for ref, pred in zip(references, predictions))
    return matches / len(references)


def groundedness_score(answer: str, context: str) -> float:
    """Estimate lexical support as the fraction of answer tokens present in context."""
    answer_tokens = _tokens(answer)
    if not answer_tokens:
        return 1.0
    return len(answer_tokens & _tokens(context)) / len(answer_tokens)


def evaluate_groundedness(
    answers: Sequence[str], contexts: Sequence[str]
) -> dict[str, Any]:
    """Summarize heuristic answer/context token-overlap scores."""
    if len(answers) != len(contexts):
        raise ValueError("answers and contexts must have the same length")
    scores = [groundedness_score(answer, context) for answer, context in zip(answers, contexts)]
    return {
        "scores": scores,
        "mean": statistics.fmean(scores) if scores else 0.0,
        "supported_fraction": sum(score >= 0.5 for score in scores) / len(scores) if scores else 0.0,
    }


def robustness_score(original: str, perturbed: str) -> float:
    """Measure output similarity for a prompt and its perturbation (0 to 1)."""
    return SequenceMatcher(None, _normalize(original), _normalize(perturbed)).ratio()


def evaluate_robustness(
    original_outputs: Sequence[str], perturbed_outputs: Sequence[str]
) -> dict[str, Any]:
    """Summarize paired output similarity across perturbations."""
    if len(original_outputs) != len(perturbed_outputs):
        raise ValueError("original_outputs and perturbed_outputs must have the same length")
    scores = [
        robustness_score(original, perturbed)
        for original, perturbed in zip(original_outputs, perturbed_outputs)
    ]
    return {"scores": scores, "mean": statistics.fmean(scores) if scores else 0.0}


def measure_latency(
    operation: Callable[..., Any], *args: Any, repeats: int = 1, **kwargs: Any
) -> dict[str, Any]:
    """Run an operation repeatedly and report elapsed milliseconds per invocation."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    durations: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation(*args, **kwargs)
        durations.append((time.perf_counter() - start) * 1000)
    ordered = sorted(durations)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "samples_ms": durations,
        "mean_ms": statistics.fmean(durations),
        "p50_ms": statistics.median(durations),
        "p95_ms": ordered[p95_index],
    }


def evaluate_records(
    records: Iterable[dict[str, str]], generate: Callable[[str], str]
) -> dict[str, Any]:
    """Run inference for records containing input, reference, and context fields."""
    rows = list(records)
    predictions = [generate(row["input"]) for row in rows]
    return {
        "sample_count": len(rows),
        "task_accuracy": task_accuracy(
            [row["reference"] for row in rows], predictions
        ),
        "groundedness": evaluate_groundedness(
            predictions, [row.get("context", "") for row in rows]
        ),
        "predictions": predictions,
    }
