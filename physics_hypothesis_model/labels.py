from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_LABEL_SCHEMA = Path("config/label_schema.json")


def load_label_schema(path: str | Path = DEFAULT_LABEL_SCHEMA) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stable_fraction(value: str, salt: str = "same_physics_v2") -> float:
    digest = hashlib.sha1(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(0xFFFFFFFFFFFF)


def stable_split(value: str, train_ratio: float = 0.8, validation_ratio: float = 0.1) -> str:
    fraction = stable_fraction(value)
    if fraction < train_ratio:
        return "train"
    if fraction < train_ratio + validation_ratio:
        return "validation"
    return "test"


def normalize_axes(axes: list[str] | str | None, schema: dict[str, Any]) -> list[str]:
    if axes is None:
        return []
    if isinstance(axes, str):
        raw_axes = [item.strip() for item in axes.split(",")]
    else:
        raw_axes = [str(item).strip() for item in axes]
    allowed = set(schema.get("mechanism_axes", []))
    return [item for item in raw_axes if item and (not allowed or item in allowed)]


def normalize_label_row(row: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    labels = schema.get("primary_labels", {})
    label = row.get("label", "weak_same_physics_candidate")
    label_spec = labels.get(label, labels.get("weak_same_physics_candidate", {}))
    pair_id = row.get("pair_id") or hashlib.sha1(
        f"{row.get('left_text', row.get('left', ''))}|{row.get('right_text', row.get('right', ''))}".encode("utf-8")
    ).hexdigest()[:16]

    axes = row.get("mechanism_axes") or row.get("axes") or row.get("positive_axes") or row.get("negative_axes")
    evidence_status = row.get("evidence_status")
    if not evidence_status:
        evidence_status = "expert_labeled" if row.get("evidence_source") == "manual_seed" else "weak_model_generated"

    return {
        "pair_id": pair_id,
        "left_text": row.get("left_text") or row.get("left") or "",
        "right_text": row.get("right_text") or row.get("right") or "",
        "label": label,
        "target_similarity": float(row.get("target_similarity", label_spec.get("target_similarity", 0.5))),
        "loss_role": row.get("loss_role", label_spec.get("loss_role", "unknown")),
        "mechanism_axes": normalize_axes(axes, schema),
        "evidence_status": evidence_status,
        "weight": float(row.get("weight", 1.0)),
        "split": row.get("split") or stable_split(pair_id),
        "evidence_source": row.get("evidence_source", "unknown"),
        "scores": row.get("scores", {}),
        "note": row.get("note", ""),
    }


def validate_label_row(row: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if row.get("label") not in schema.get("primary_labels", {}):
        errors.append(f"unknown label: {row.get('label')}")
    if row.get("evidence_status") not in schema.get("evidence_status", []):
        errors.append(f"unknown evidence_status: {row.get('evidence_status')}")
    if not row.get("left_text") or not row.get("right_text"):
        errors.append("left_text and right_text are required")
    if not 0.0 <= float(row.get("target_similarity", -1.0)) <= 1.0:
        errors.append("target_similarity must be between 0 and 1")
    if float(row.get("weight", 0.0)) <= 0.0:
        errors.append("weight must be positive")
    return errors

