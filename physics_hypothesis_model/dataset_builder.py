from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl, write_json, write_jsonl
from .labels import load_label_schema, normalize_label_row, validate_label_row
from .schema import CandidateLink, ExpertReviewItem, PaperRecord
from .taxonomy import tag_label


def load_training_rows(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    return list(read_jsonl(source))


def build_contrastive_dataset(
    rows: list[dict[str, Any]],
    out_dir: str | Path,
    label_schema_path: str | Path = "config/label_schema.json",
) -> dict[str, Any]:
    schema = load_label_schema(label_schema_path)
    normalized = [normalize_label_row(row, schema) for row in rows]
    validation_errors = {
        row["pair_id"]: validate_label_row(row, schema)
        for row in normalized
        if validate_label_row(row, schema)
    }
    if validation_errors:
        detail = "; ".join(f"{pair_id}: {errors}" for pair_id, errors in validation_errors.items())
        raise ValueError(f"Invalid training rows: {detail}")

    output = Path(out_dir)
    split_rows = {
        "train": [row for row in normalized if row["split"] == "train"],
        "validation": [row for row in normalized if row["split"] == "validation"],
        "test": [row for row in normalized if row["split"] == "test"],
    }
    for split, items in split_rows.items():
        write_jsonl(output / f"{split}.jsonl", items)

    label_counts = Counter(row["label"] for row in normalized)
    evidence_counts = Counter(row["evidence_status"] for row in normalized)
    split_counts = {split: len(items) for split, items in split_rows.items()}
    manifest = {
        "dataset_version": "v2.0",
        "rows": len(normalized),
        "splits": split_counts,
        "labels": dict(sorted(label_counts.items())),
        "evidence_status": dict(sorted(evidence_counts.items())),
        "files": {
            split: str((output / f"{split}.jsonl").resolve())
            for split in split_rows
        },
        "label_schema": str(Path(label_schema_path).resolve()),
        "training_note": (
            "Use train.jsonl for contrastive fine-tuning, validation.jsonl for model selection, "
            "and test.jsonl only for final retrieval/hard-negative reporting."
        ),
    }
    write_json(output / "dataset_manifest.json", manifest)
    return manifest


def proposed_label(candidate: CandidateLink) -> str:
    if candidate.confidence_bucket == "high":
        return "same_physics"
    if candidate.mechanism_similarity < 0.05 and not candidate.bridge_mechanisms:
        return "hard_negative"
    return "weak_same_physics_candidate"


def axes_from_candidate(candidate: CandidateLink) -> list[str]:
    labels = {tag_label(tag) for tag in candidate.bridge_mechanisms}
    axis_map = {
        "hamiltonian": "effective_hamiltonian",
        "hubbard": "effective_hamiltonian",
        "symmetry": "symmetry",
        "universality": "universality_class",
        "order": "order_parameter",
        "descriptor": "material_descriptor",
        "trend": "experimental_trend",
        "topological": "topological_invariant",
        "fractionalization": "fractionalization",
        "gauge": "gauge_structure",
        "energy": "energy_scale",
        "dimensional": "dimensionality",
        "pairing": "pairing_mechanism",
        "correlation": "correlation_strength",
    }
    axes: set[str] = set()
    for label in labels:
        lower = label.lower()
        for keyword, axis in axis_map.items():
            if keyword in lower:
                axes.add(axis)
    if candidate.descriptor_overlap:
        axes.add("material_descriptor")
    return sorted(axes)


def build_annotation_queue(
    papers: list[PaperRecord],
    candidates: list[CandidateLink],
    out_path: str | Path,
    label_schema_path: str | Path = "config/label_schema.json",
    limit: int = 100,
) -> list[dict[str, Any]]:
    schema = load_label_schema(label_schema_path)
    paper_by_id = {paper.paper_id: paper for paper in papers}
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates[:limit], start=1):
        source = paper_by_id[candidate.source_id]
        target = paper_by_id[candidate.target_id]
        item = ExpertReviewItem(
            review_id=f"review_{index:04d}_{candidate.source_id}__{candidate.target_id}",
            source_id=source.paper_id,
            target_id=target.paper_id,
            source_title=source.title,
            target_title=target.title,
            proposed_label=proposed_label(candidate),
            mechanism_axes=axes_from_candidate(candidate),
            evidence_status="weak_model_generated",
            scores={
                "topic_distance": candidate.topic_distance,
                "mechanism_similarity": candidate.mechanism_similarity,
                "score": candidate.score,
                "empirical_p_value": candidate.empirical_p_value if candidate.empirical_p_value is not None else 1.0,
                "fdr_q_value": candidate.fdr_q_value if candidate.fdr_q_value is not None else 1.0,
                "null_percentile": candidate.null_percentile if candidate.null_percentile is not None else 0.0,
            },
            review_dimensions=schema.get("review_dimensions", []),
            instructions=(
                "Label whether this is same_physics, adjacent_not_same, or hard_negative. "
                "Judge the mechanism, not the fluency of the generated hypothesis."
            ),
        )
        rows.append(item.to_json())
    write_jsonl(out_path, rows)
    return rows

