from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl, write_json, write_jsonl


DEFAULT_REVIEW_DIMENSIONS = [
    "novelty",
    "physics_plausibility",
    "feasibility",
    "testability",
]


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def update_elo(rating_a: float, rating_b: float, outcome_a: float, k_factor: float = 24.0) -> tuple[float, float]:
    expected_a = expected_score(rating_a, rating_b)
    expected_b = 1.0 - expected_a
    outcome_b = 1.0 - outcome_a
    return (
        round(rating_a + k_factor * (outcome_a - expected_a), 2),
        round(rating_b + k_factor * (outcome_b - expected_b), 2),
    )


def initialize_ratings(review_queue_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    rows = list(read_jsonl(review_queue_path))
    ratings = {
        row["review_id"]: {dimension: 1000.0 for dimension in DEFAULT_REVIEW_DIMENSIONS}
        for row in rows
    }
    payload = {
        "version": "v2.3",
        "rating_system": "optional_pairwise_elo",
        "note": "Use only after experts compare hypothesis cards pairwise. Keep dimensions separate.",
        "ratings": ratings,
    }
    write_json(out_path, payload)
    return payload


def apply_pairwise_reviews(
    ratings_path: str | Path,
    comparisons_path: str | Path,
    out_path: str | Path,
    k_factor: float = 24.0,
) -> dict[str, Any]:
    payload = json.loads(Path(ratings_path).read_text(encoding="utf-8"))
    ratings: dict[str, dict[str, float]] = payload.get("ratings", {})
    comparisons = list(read_jsonl(comparisons_path)) if Path(comparisons_path).exists() else []
    for comparison in comparisons:
        left_id = comparison["left_review_id"]
        right_id = comparison["right_review_id"]
        dimension = comparison["dimension"]
        winner = comparison.get("winner")
        if left_id not in ratings or right_id not in ratings:
            continue
        if dimension not in ratings[left_id] or dimension not in ratings[right_id]:
            continue
        if winner == "left":
            outcome = 1.0
        elif winner == "right":
            outcome = 0.0
        else:
            outcome = 0.5
        left_rating, right_rating = update_elo(
            ratings[left_id][dimension],
            ratings[right_id][dimension],
            outcome,
            k_factor=k_factor,
        )
        ratings[left_id][dimension] = left_rating
        ratings[right_id][dimension] = right_rating
    payload["ratings"] = ratings
    payload["comparisons_applied"] = len(comparisons)
    write_json(out_path, payload)
    return payload


def write_pairwise_template(review_queue_path: str | Path, out_path: str | Path, limit: int = 20) -> list[dict[str, Any]]:
    rows = list(read_jsonl(review_queue_path))[:limit]
    comparisons: list[dict[str, Any]] = []
    for index in range(0, max(0, len(rows) - 1), 2):
        left = rows[index]
        right = rows[index + 1]
        comparisons.append(
            {
                "left_review_id": left["review_id"],
                "right_review_id": right["review_id"],
                "dimension": "physics_plausibility",
                "winner": "tie",
                "reviewer": "",
                "rationale": "",
            }
        )
    write_jsonl(out_path, comparisons)
    return comparisons

