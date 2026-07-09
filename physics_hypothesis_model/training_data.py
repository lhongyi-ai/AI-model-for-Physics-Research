from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import CandidateLink, PaperRecord
from .taxonomy import tag_label


def read_seed_pairs(path: str | Path) -> list[dict[str, Any]]:
    seed_path = Path(path)
    if not seed_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in seed_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def seed_pair_to_training_row(row: dict[str, Any]) -> dict[str, Any]:
    label = row.get("label", "unlabeled")
    if label == "same_physics":
        target = 1.0
        loss_role = "positive"
    elif label == "hard_negative":
        target = 0.0
        loss_role = "hard_negative"
    else:
        target = 0.35
        loss_role = "adjacent"

    return {
        "pair_id": row.get("pair_id"),
        "left_text": row.get("left"),
        "right_text": row.get("right"),
        "label": label,
        "target_similarity": target,
        "loss_role": loss_role,
        "evidence_source": "manual_seed",
        "axes": row.get("positive_axes") or row.get("negative_axes") or [],
        "weight": 1.0,
        "note": row.get("note", ""),
    }


def candidate_to_weak_training_row(
    candidate: CandidateLink,
    paper_by_id: dict[str, PaperRecord],
    index: int,
) -> dict[str, Any]:
    source = paper_by_id[candidate.source_id]
    target = paper_by_id[candidate.target_id]
    bridge_labels = [tag_label(tag) for tag in candidate.bridge_mechanisms]
    q_value = candidate.fdr_q_value if candidate.fdr_q_value is not None else 1.0
    target_similarity = max(0.0, min(1.0, candidate.mechanism_similarity))
    weight = round(max(0.05, min(0.75, 1.0 - q_value)), 4)

    return {
        "pair_id": f"weak_candidate_{index:04d}_{candidate.source_id}__{candidate.target_id}",
        "left_text": f"{source.title}\n{source.abstract}",
        "right_text": f"{target.title}\n{target.abstract}",
        "label": "weak_same_physics_candidate",
        "target_similarity": round(target_similarity, 4),
        "loss_role": "weak_positive",
        "evidence_source": "local_candidate_pipeline",
        "axes": bridge_labels,
        "weight": weight,
        "scores": {
            "topic_distance": candidate.topic_distance,
            "mechanism_similarity": candidate.mechanism_similarity,
            "score": candidate.score,
            "empirical_p_value": candidate.empirical_p_value,
            "fdr_q_value": candidate.fdr_q_value,
            "null_percentile": candidate.null_percentile,
        },
        "note": "Weak label: use for bootstrapping or review queue, not as trusted ground truth.",
    }


def build_training_rows(
    papers: list[PaperRecord],
    candidates: list[CandidateLink],
    seed_path: str | Path = "data/seed_same_physics_pairs.jsonl",
    weak_limit: int = 50,
) -> list[dict[str, Any]]:
    rows = [seed_pair_to_training_row(row) for row in read_seed_pairs(seed_path)]
    paper_by_id = {paper.paper_id: paper for paper in papers}
    for index, candidate in enumerate(candidates[:weak_limit], start=1):
        rows.append(candidate_to_weak_training_row(candidate, paper_by_id, index))
    return rows

