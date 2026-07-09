from __future__ import annotations

import itertools

from .distance import make_candidate
from .indexes import overlap_features, pair_index_scores
from .schema import CandidateLink, PaperRecord


def enrich_candidate(candidate: CandidateLink, left: PaperRecord, right: PaperRecord) -> CandidateLink:
    index_scores = pair_index_scores(left, right)
    descriptor_overlap = overlap_features(left, right, "equation_descriptor")
    materials_overlap = overlap_features(left, right, "materials_property")
    descriptor_score = index_scores.get("equation_descriptor", 0.0)
    materials_score = index_scores.get("materials_property", 0.0)
    mechanism_score = index_scores.get("mechanism_embedding", candidate.mechanism_similarity)

    boosted_score = (
        0.35 * candidate.topic_distance
        + 0.30 * mechanism_score
        + 0.15 * descriptor_score
        + 0.10 * materials_score
        + 0.10 * candidate.cluster_distance
    )
    if descriptor_overlap:
        boosted_score += min(0.05, 0.01 * len(descriptor_overlap))
    if materials_overlap:
        boosted_score += min(0.05, 0.01 * len(materials_overlap))

    candidate.descriptor_overlap = descriptor_overlap
    candidate.materials_overlap = materials_overlap
    candidate.index_scores = index_scores
    candidate.score = round(min(boosted_score, 1.0), 4)
    candidate.rationale = (
        f"{candidate.rationale} V2 index scores: topic={index_scores.get('topic_citation', 0.0):.2f}, "
        f"mechanism={mechanism_score:.2f}, descriptor={descriptor_score:.2f}, "
        f"materials={materials_score:.2f}."
    )
    return candidate


def generate_v2_candidates(
    papers: list[PaperRecord],
    min_topic_distance: float = 0.55,
    min_mechanism_similarity: float = 0.02,
    top_k: int = 50,
) -> list[CandidateLink]:
    candidates: list[CandidateLink] = []
    for left, right in itertools.combinations(papers, 2):
        candidate = enrich_candidate(make_candidate(left, right), left, right)
        has_bridge = bool(candidate.bridge_mechanisms)
        has_descriptor = bool(candidate.descriptor_overlap)
        if candidate.topic_distance >= min_topic_distance and (
            candidate.mechanism_similarity >= min_mechanism_similarity or has_bridge or has_descriptor
        ):
            candidates.append(candidate)
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:top_k]


def all_v2_pair_background(papers: list[PaperRecord]) -> list[CandidateLink]:
    return [
        enrich_candidate(make_candidate(left, right), left, right)
        for left, right in itertools.combinations(papers, 2)
    ]
