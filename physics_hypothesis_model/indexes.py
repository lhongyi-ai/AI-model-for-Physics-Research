from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from .distance import jaccard, tokenize, weighted_jaccard
from .io_utils import write_json
from .schema import PaperRecord, RetrievalIndexEntry
from .taxonomy import tag_label


INDEX_SPACES = [
    "topic_citation",
    "mechanism_embedding",
    "equation_descriptor",
    "materials_property",
]

DESCRIPTOR_TERMS = [
    "hamiltonian",
    "hubbard",
    "u/t",
    "superexchange",
    "exchange",
    "doping",
    "pressure",
    "strain",
    "symmetry",
    "order parameter",
    "universality",
    "critical",
    "phase transition",
    "bandwidth",
    "covalency",
    "spin orbit",
    "topological",
    "gap",
    "fermi",
    "pairing",
    "tc",
]

PROPERTY_TERMS = [
    "superconduct",
    "magnet",
    "insulator",
    "metal",
    "semiconductor",
    "cuprate",
    "oxide",
    "perovskite",
    "layer",
    "thin film",
    "crystal",
    "lattice",
    "stability",
    "synthesis",
]


def normalized_features(items: Iterable[str]) -> list[str]:
    return sorted({item.lower().strip() for item in items if item and item.lower().strip()})


def term_features(text: str, terms: list[str]) -> list[str]:
    lower = text.lower()
    features = []
    for term in terms:
        pattern = re.escape(term).replace(r"\ ", r"[\s-]+")
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", lower):
            features.append(term)
    return normalized_features(features)


def formula_features(text: str) -> list[str]:
    formulas = re.findall(r"\b(?:[A-Z][a-z]?\d*){2,}\b", text)
    cleaned = [
        item
        for item in formulas
        if len(item) <= 24 and not item.isupper() and any(char.isdigit() for char in item)
    ]
    return normalized_features(cleaned)


def paper_features(paper: PaperRecord, space: str) -> list[str]:
    text = f"{paper.title} {paper.abstract} {paper.text_sample[:4000]}"
    if space == "topic_citation":
        return normalized_features(tokenize(f"{paper.title} {paper.abstract}")[:120])
    if space == "mechanism_embedding":
        return normalized_features([tag_label(tag) for tag in paper.mechanism_tags])
    if space == "equation_descriptor":
        return term_features(text, DESCRIPTOR_TERMS)
    if space == "materials_property":
        return normalized_features(term_features(text, PROPERTY_TERMS) + formula_features(text))
    raise ValueError(f"Unknown index space: {space}")


def build_index_entries(papers: list[PaperRecord]) -> dict[str, list[RetrievalIndexEntry]]:
    indexes: dict[str, list[RetrievalIndexEntry]] = {}
    for space in INDEX_SPACES:
        entries: list[RetrievalIndexEntry] = []
        for paper in papers:
            features = paper_features(paper, space)
            counts = Counter(features)
            entries.append(
                RetrievalIndexEntry(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    space=space,
                    features=features,
                    weights={key: float(value) for key, value in counts.items()},
                )
            )
        indexes[space] = entries
    return indexes


def score_feature_sets(left: list[str], right: list[str]) -> float:
    return jaccard(set(left), set(right))


def overlap_features(left: PaperRecord, right: PaperRecord, space: str) -> list[str]:
    return sorted(set(paper_features(left, space)) & set(paper_features(right, space)))


def pair_index_scores(left: PaperRecord, right: PaperRecord) -> dict[str, float]:
    scores: dict[str, float] = {}
    for space in INDEX_SPACES:
        left_features = paper_features(left, space)
        right_features = paper_features(right, space)
        if space == "topic_citation":
            scores[space] = round(weighted_jaccard(Counter(left_features), Counter(right_features)), 4)
        else:
            scores[space] = round(score_feature_sets(left_features, right_features), 4)
    return scores


def write_indexes(papers: list[PaperRecord], out_dir: str | Path) -> dict[str, str]:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    indexes = build_index_entries(papers)
    files: dict[str, str] = {}
    for space, entries in indexes.items():
        path = output / f"{space}.json"
        write_json(path, [entry.to_json() for entry in entries])
        files[space] = str(path.resolve())
    manifest = {
        "index_version": "v2.2",
        "backend": "local_json_sparse_features",
        "spaces": INDEX_SPACES,
        "files": files,
        "future_dense_backend": "Replace mechanism_embedding with PhysBERT embeddings in FAISS or Qdrant.",
    }
    write_json(output / "index_manifest.json", manifest)
    return files

