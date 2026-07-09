from __future__ import annotations

from pathlib import Path
from typing import Any

from .calibration import calibrate_candidates, calibration_report
from .dataset_builder import build_annotation_queue, build_contrastive_dataset
from .embedding_training import write_training_manifest
from .evidence_pack import write_evidence_packs
from .indexes import write_indexes
from .ingest import ingest_directory
from .io_utils import write_json, write_jsonl
from .review import initialize_ratings, write_pairwise_template
from .schema import PaperRecord
from .taxonomy import load_taxonomy
from .training_data import build_training_rows
from .v2_candidates import all_v2_pair_background, generate_v2_candidates
from .zotero import write_bibtex


def run_v2_pipeline(
    pdf_dir: str | Path = "A few papers to reference",
    taxonomy_path: str | Path = "config/mechanism_taxonomy.json",
    label_schema_path: str | Path = "config/label_schema.json",
    out_dir: str | Path = "outputs/v2",
    bib_out: str | Path = "zotero/references.bib",
    seed_pairs: str | Path = "data/seed_same_physics_pairs.jsonl",
    max_pages: int | None = None,
    top_k: int = 50,
    evidence_limit: int = 12,
    review_limit: int = 50,
) -> dict[str, Any]:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    taxonomy = load_taxonomy(taxonomy_path)

    papers: list[PaperRecord] = ingest_directory(pdf_dir, taxonomy, max_pages=max_pages)
    papers_path = output / "papers.jsonl"
    write_jsonl(papers_path, [paper.to_json() for paper in papers])

    candidates = generate_v2_candidates(papers, top_k=top_k)
    background = all_v2_pair_background(papers)
    candidates = calibrate_candidates(candidates, papers, background=background, use_matched_nulls=True)
    candidates_path = output / "candidates.jsonl"
    write_jsonl(candidates_path, [candidate.to_json() for candidate in candidates])

    calibration_path = output / "calibration_report.json"
    write_json(calibration_path, calibration_report(candidates))

    training_pairs = build_training_rows(papers, candidates, seed_path=seed_pairs, weak_limit=top_k)
    training_pairs_path = output / "training_pairs.jsonl"
    write_jsonl(training_pairs_path, training_pairs)

    dataset_dir = output / "training_dataset"
    dataset_manifest = build_contrastive_dataset(training_pairs, dataset_dir, label_schema_path=label_schema_path)

    model_dir = output / "model_training"
    training_manifest = write_training_manifest(dataset_dir, model_dir)

    index_dir = output / "indexes"
    index_files = write_indexes(papers, index_dir)

    evidence_dir = output / "evidence_packs"
    evidence_packs = write_evidence_packs(candidates, papers, evidence_dir, limit=evidence_limit)

    review_queue_path = output / "review_queue.jsonl"
    review_rows = build_annotation_queue(
        papers,
        candidates,
        review_queue_path,
        label_schema_path=label_schema_path,
        limit=review_limit,
    )
    pairwise_template_path = output / "pairwise_review_template.jsonl"
    pairwise_rows = write_pairwise_template(review_queue_path, pairwise_template_path)
    ratings_path = output / "elo_ratings.json"
    initialize_ratings(review_queue_path, ratings_path)

    write_bibtex(bib_out, papers)

    summary = {
        "version": "v2",
        "milestones": {
            "v2.0_data_spec": {
                "label_schema": str(Path(label_schema_path).resolve()),
                "training_pairs": len(training_pairs),
                "dataset_manifest": str((dataset_dir / "dataset_manifest.json").resolve()),
            },
            "v2.1_model_training": {
                "training_manifest": str((model_dir / "training_manifest.json").resolve()),
                "base_encoder": training_manifest["base_model"],
                "parameter_scale": training_manifest["parameter_scale"],
            },
            "v2.2_rag_system": {
                "index_manifest": str((index_dir / "index_manifest.json").resolve()),
                "evidence_packs": len(evidence_packs),
                "index_files": index_files,
            },
            "v2.3_calibration_review": {
                "calibration_report": str(calibration_path.resolve()),
                "review_queue": str(review_queue_path.resolve()),
                "pairwise_review_template": str(pairwise_template_path.resolve()),
                "elo_ratings": str(ratings_path.resolve()),
            },
        },
        "papers": len(papers),
        "candidates": len(candidates),
        "review_items": len(review_rows),
        "pairwise_template_items": len(pairwise_rows),
        "outputs": {
            "papers": str(papers_path.resolve()),
            "candidates": str(candidates_path.resolve()),
            "training_pairs": str(training_pairs_path.resolve()),
            "training_dataset": str(dataset_dir.resolve()),
            "model_training": str(model_dir.resolve()),
            "indexes": str(index_dir.resolve()),
            "evidence_packs": str(evidence_dir.resolve()),
            "bibtex": str(Path(bib_out).resolve()),
        },
        "dataset": dataset_manifest,
    }
    write_json(output / "v2_run_summary.json", summary)
    return summary

