from __future__ import annotations

import subprocess
import sys
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("$ " + " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    run(
        [
            sys.executable,
            "-m",
            "physics_hypothesis_model.cli",
            "all",
            "--pdf-dir",
            "A few papers to reference",
            "--out-dir",
            "outputs/research_corpus",
            "--bib-out",
            "zotero/references.bib",
            "--card-count",
            "5",
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "physics_hypothesis_model.cli",
            "v2-all",
            "--pdf-dir",
            "A few papers to reference",
            "--out-dir",
            "outputs/v2",
            "--bib-out",
            "zotero/references.bib",
            "--top-k",
            "45",
            "--evidence-limit",
            "5",
        ]
    )

    required = [
        ROOT / "outputs/research_corpus/papers.jsonl",
        ROOT / "outputs/research_corpus/candidates.jsonl",
        ROOT / "outputs/research_corpus/training_pairs.jsonl",
        ROOT / "outputs/research_corpus/cards/cards_index.json",
        ROOT / "zotero/references.bib",
        ROOT / "outputs/v2/v2_run_summary.json",
        ROOT / "outputs/v2/training_dataset/dataset_manifest.json",
        ROOT / "outputs/v2/model_training/training_manifest.json",
        ROOT / "outputs/v2/indexes/index_manifest.json",
        ROOT / "outputs/v2/evidence_packs/evidence_pack_index.json",
        ROOT / "outputs/v2/review_queue.jsonl",
        ROOT / "outputs/v2/calibration_report.json",
    ]
    missing = [path for path in required if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise SystemExit(f"Missing output files: {missing}")

    candidates = [
        json.loads(line)
        for line in (ROOT / "outputs/research_corpus/candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not candidates:
        raise SystemExit("No candidates generated.")
    for field in ["empirical_p_value", "fdr_q_value", "null_percentile"]:
        if candidates[0].get(field) is None:
            raise SystemExit(f"Missing calibrated candidate field: {field}")

    cards = json.loads((ROOT / "outputs/research_corpus/cards/cards_index.json").read_text(encoding="utf-8"))
    if not cards:
        raise SystemExit("No hypothesis cards generated.")
    for field in ["empirical_p_value", "fdr_q_value", "null_percentile"]:
        if field not in cards[0].get("scores", {}):
            raise SystemExit(f"Missing calibrated card score: {field}")

    training_pairs = [
        json.loads(line)
        for line in (ROOT / "outputs/research_corpus/training_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = {row.get("label") for row in training_pairs}
    if "same_physics" not in labels or "hard_negative" not in labels:
        raise SystemExit(f"Training data is missing required seed labels: {labels}")

    v2_candidates = [
        json.loads(line)
        for line in (ROOT / "outputs/v2/candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not v2_candidates:
        raise SystemExit("No v2 candidates generated.")
    for field in ["matched_nulls", "confidence_bucket", "index_scores", "descriptor_overlap", "materials_overlap"]:
        if field not in v2_candidates[0]:
            raise SystemExit(f"Missing v2 candidate field: {field}")

    dataset_manifest = json.loads((ROOT / "outputs/v2/training_dataset/dataset_manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("rows", 0) <= 0:
        raise SystemExit("V2 dataset manifest has no rows.")

    index_manifest = json.loads((ROOT / "outputs/v2/indexes/index_manifest.json").read_text(encoding="utf-8"))
    expected_spaces = {"topic_citation", "mechanism_embedding", "equation_descriptor", "materials_property"}
    if set(index_manifest.get("spaces", [])) != expected_spaces:
        raise SystemExit(f"Unexpected v2 index spaces: {index_manifest.get('spaces')}")

    evidence_index = json.loads((ROOT / "outputs/v2/evidence_packs/evidence_pack_index.json").read_text(encoding="utf-8"))
    if not evidence_index:
        raise SystemExit("No v2 evidence packs generated.")

    review_rows = [
        json.loads(line)
        for line in (ROOT / "outputs/v2/review_queue.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not review_rows:
        raise SystemExit("No v2 review queue rows generated.")
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
