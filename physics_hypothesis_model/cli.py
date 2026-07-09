from __future__ import annotations

import argparse
import json
from pathlib import Path

from .calibration import calibrate_candidates
from .cards import make_card, write_cards
from .distance import generate_candidates
from .ingest import ingest_directory
from .io_utils import read_jsonl, write_json, write_jsonl
from .schema import CandidateLink, PaperRecord
from .taxonomy import load_taxonomy
from .training_data import build_training_rows
from .v2_pipeline import run_v2_pipeline
from .zotero import write_bibtex


def paper_from_json(data: dict) -> PaperRecord:
    return PaperRecord(**data)


def candidate_from_json(data: dict) -> CandidateLink:
    return CandidateLink(**data)


def load_papers(path: str | Path) -> list[PaperRecord]:
    return [paper_from_json(row) for row in read_jsonl(path)]


def load_candidates(path: str | Path) -> list[CandidateLink]:
    return [candidate_from_json(row) for row in read_jsonl(path)]


def cmd_ingest(args: argparse.Namespace) -> None:
    taxonomy = load_taxonomy(args.taxonomy)
    papers = ingest_directory(args.pdf_dir, taxonomy, max_pages=args.max_pages)
    write_jsonl(args.out, [paper.to_json() for paper in papers])
    print(f"Ingested {len(papers)} papers -> {args.out}")


def cmd_candidates(args: argparse.Namespace) -> None:
    papers = load_papers(args.papers)
    candidates = generate_candidates(
        papers,
        min_topic_distance=args.min_topic_distance,
        min_mechanism_similarity=args.min_mechanism_similarity,
        top_k=args.top_k,
    )
    if args.calibrate:
        candidates = calibrate_candidates(candidates, papers)
    write_jsonl(args.out, [candidate.to_json() for candidate in candidates])
    print(f"Generated {len(candidates)} candidates -> {args.out}")


def cmd_cards(args: argparse.Namespace) -> None:
    papers = load_papers(args.papers)
    candidates = load_candidates(args.candidates)
    cards = [make_card(candidate, papers, index + 1) for index, candidate in enumerate(candidates[: args.top_k])]
    write_cards(cards, papers, args.out_dir)
    write_json(Path(args.out_dir) / "cards_index.json", [card.to_json() for card in cards])
    print(f"Wrote {len(cards)} hypothesis cards -> {args.out_dir}")


def cmd_zotero(args: argparse.Namespace) -> None:
    papers = load_papers(args.papers)
    write_bibtex(args.out, papers)
    print(f"Wrote Zotero-compatible BibTeX -> {args.out}")


def cmd_training_data(args: argparse.Namespace) -> None:
    papers = load_papers(args.papers)
    candidates = load_candidates(args.candidates)
    rows = build_training_rows(
        papers,
        candidates,
        seed_path=args.seed_pairs,
        weak_limit=args.weak_limit,
    )
    write_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} training pairs -> {args.out}")


def cmd_all(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    papers_path = out_dir / "papers.jsonl"
    candidates_path = out_dir / "candidates.jsonl"
    training_path = out_dir / "training_pairs.jsonl"
    cards_dir = out_dir / "cards"
    bib_path = Path(args.bib_out)

    taxonomy = load_taxonomy(args.taxonomy)
    papers = ingest_directory(args.pdf_dir, taxonomy, max_pages=args.max_pages)
    write_jsonl(papers_path, [paper.to_json() for paper in papers])

    candidates = generate_candidates(
        papers,
        min_topic_distance=args.min_topic_distance,
        min_mechanism_similarity=args.min_mechanism_similarity,
        top_k=args.top_k,
    )
    if args.calibrate:
        candidates = calibrate_candidates(candidates, papers)
    write_jsonl(candidates_path, [candidate.to_json() for candidate in candidates])

    cards = [make_card(candidate, papers, index + 1) for index, candidate in enumerate(candidates[: args.card_count])]
    write_cards(cards, papers, cards_dir)
    write_json(cards_dir / "cards_index.json", [card.to_json() for card in cards])
    training_rows = build_training_rows(
        papers,
        candidates,
        seed_path=args.seed_pairs,
        weak_limit=args.weak_limit,
    )
    write_jsonl(training_path, training_rows)
    write_bibtex(bib_path, papers)

    summary = {
        "papers": len(papers),
        "candidates": len(candidates),
        "cards": len(cards),
        "training_pairs": len(training_rows),
        "papers_path": str(papers_path),
        "candidates_path": str(candidates_path),
        "training_pairs_path": str(training_path),
        "cards_dir": str(cards_dir),
        "bibtex_path": str(bib_path),
        "calibrated": args.calibrate,
    }
    write_json(out_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def cmd_v2_all(args: argparse.Namespace) -> None:
    summary = run_v2_pipeline(
        pdf_dir=args.pdf_dir,
        taxonomy_path=args.taxonomy,
        label_schema_path=args.label_schema,
        out_dir=args.out_dir,
        bib_out=args.bib_out,
        seed_pairs=args.seed_pairs,
        max_pages=args.max_pages,
        top_k=args.top_k,
        evidence_limit=args.evidence_limit,
        review_limit=args.review_limit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a physics hypothesis model prototype.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("--pdf-dir", default="A few papers to reference")
    ingest.add_argument("--taxonomy", default="config/mechanism_taxonomy.json")
    ingest.add_argument("--out", default="outputs/research_corpus/papers.jsonl")
    ingest.add_argument("--max-pages", type=int, default=None)
    ingest.set_defaults(func=cmd_ingest)

    candidates = subparsers.add_parser("candidates")
    candidates.add_argument("--papers", default="outputs/research_corpus/papers.jsonl")
    candidates.add_argument("--out", default="outputs/research_corpus/candidates.jsonl")
    candidates.add_argument("--top-k", type=int, default=25)
    candidates.add_argument("--min-topic-distance", type=float, default=0.55)
    candidates.add_argument("--min-mechanism-similarity", type=float, default=0.02)
    candidates.add_argument("--no-calibration", action="store_false", dest="calibrate")
    candidates.set_defaults(calibrate=True)
    candidates.set_defaults(func=cmd_candidates)

    cards = subparsers.add_parser("cards")
    cards.add_argument("--papers", default="outputs/research_corpus/papers.jsonl")
    cards.add_argument("--candidates", default="outputs/research_corpus/candidates.jsonl")
    cards.add_argument("--out-dir", default="outputs/research_corpus/cards")
    cards.add_argument("--top-k", type=int, default=10)
    cards.set_defaults(func=cmd_cards)

    zotero = subparsers.add_parser("zotero-bib")
    zotero.add_argument("--papers", default="outputs/research_corpus/papers.jsonl")
    zotero.add_argument("--out", default="zotero/references.bib")
    zotero.set_defaults(func=cmd_zotero)

    training = subparsers.add_parser("training-data")
    training.add_argument("--papers", default="outputs/research_corpus/papers.jsonl")
    training.add_argument("--candidates", default="outputs/research_corpus/candidates.jsonl")
    training.add_argument("--seed-pairs", default="data/seed_same_physics_pairs.jsonl")
    training.add_argument("--weak-limit", type=int, default=50)
    training.add_argument("--out", default="outputs/research_corpus/training_pairs.jsonl")
    training.set_defaults(func=cmd_training_data)

    all_cmd = subparsers.add_parser("all")
    all_cmd.add_argument("--pdf-dir", default="A few papers to reference")
    all_cmd.add_argument("--taxonomy", default="config/mechanism_taxonomy.json")
    all_cmd.add_argument("--out-dir", default="outputs/research_corpus")
    all_cmd.add_argument("--bib-out", default="zotero/references.bib")
    all_cmd.add_argument("--max-pages", type=int, default=None)
    all_cmd.add_argument("--top-k", type=int, default=25)
    all_cmd.add_argument("--card-count", type=int, default=8)
    all_cmd.add_argument("--seed-pairs", default="data/seed_same_physics_pairs.jsonl")
    all_cmd.add_argument("--weak-limit", type=int, default=50)
    all_cmd.add_argument("--min-topic-distance", type=float, default=0.55)
    all_cmd.add_argument("--min-mechanism-similarity", type=float, default=0.02)
    all_cmd.add_argument("--no-calibration", action="store_false", dest="calibrate")
    all_cmd.set_defaults(calibrate=True)
    all_cmd.set_defaults(func=cmd_all)

    v2_all = subparsers.add_parser("v2-all")
    v2_all.add_argument("--pdf-dir", default="A few papers to reference")
    v2_all.add_argument("--taxonomy", default="config/mechanism_taxonomy.json")
    v2_all.add_argument("--label-schema", default="config/label_schema.json")
    v2_all.add_argument("--out-dir", default="outputs/v2")
    v2_all.add_argument("--bib-out", default="zotero/references.bib")
    v2_all.add_argument("--seed-pairs", default="data/seed_same_physics_pairs.jsonl")
    v2_all.add_argument("--max-pages", type=int, default=None)
    v2_all.add_argument("--top-k", type=int, default=50)
    v2_all.add_argument("--evidence-limit", type=int, default=12)
    v2_all.add_argument("--review-limit", type=int, default=50)
    v2_all.set_defaults(func=cmd_v2_all)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
