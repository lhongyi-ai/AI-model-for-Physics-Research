from __future__ import annotations

import itertools
import math
import re
from collections import Counter

from .schema import CandidateLink, PaperRecord
from .taxonomy import tag_label


STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "into",
    "using",
    "through",
    "have",
    "has",
    "its",
    "our",
    "can",
    "will",
    "their",
    "large",
    "model",
    "models",
    "paper",
    "study",
    "work",
    "results",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z][a-z0-9_+-]{2,}", text.lower())
    return [token for token in tokens if token not in STOPWORDS and not token.isdigit()]


def weighted_jaccard(left: Counter, right: Counter) -> float:
    if not left or not right:
        return 0.0
    keys = set(left) | set(right)
    overlap = sum(min(left[key], right[key]) for key in keys)
    union = sum(max(left[key], right[key]) for key in keys)
    return overlap / union if union else 0.0


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def paper_topic_counter(paper: PaperRecord) -> Counter:
    return Counter(tokenize(f"{paper.title} {paper.abstract}"))


def preferred_bridges(left: PaperRecord, right: PaperRecord) -> list[str]:
    bridges = sorted(set(left.mechanism_tags) & set(right.mechanism_tags))
    domain = [
        tag
        for tag in bridges
        if tag.startswith("physics_mechanism:") or tag.startswith("materials_chemistry:")
    ]
    return domain or bridges


def cluster_distance(left: PaperRecord, right: PaperRecord) -> float:
    return 1.0 - jaccard(set(left.clusters), set(right.clusters))


def make_candidate(left: PaperRecord, right: PaperRecord) -> CandidateLink:
    topic_similarity = weighted_jaccard(paper_topic_counter(left), paper_topic_counter(right))
    topic_dist = 1.0 - topic_similarity
    mechanism_sim = jaccard(set(left.mechanism_tags), set(right.mechanism_tags))
    cdist = cluster_distance(left, right)
    bridges = preferred_bridges(left, right)
    score = 0.45 * topic_dist + 0.40 * mechanism_sim + 0.15 * cdist
    if bridges:
        score += min(0.10, math.log1p(len(bridges)) / 25)
    score = min(score, 1.0)

    readable = ", ".join(tag_label(tag) for tag in bridges[:5]) or "weak shared mechanism signal"
    rationale = (
        f"Topic distance is {topic_dist:.2f}, cluster distance is {cdist:.2f}, "
        f"and shared mechanism tags include {readable}."
    )
    return CandidateLink(
        source_id=left.paper_id,
        target_id=right.paper_id,
        topic_distance=round(topic_dist, 4),
        mechanism_similarity=round(mechanism_sim, 4),
        cluster_distance=round(cdist, 4),
        score=round(score, 4),
        bridge_mechanisms=bridges,
        source_clusters=left.clusters,
        target_clusters=right.clusters,
        rationale=rationale,
    )


def generate_candidates(
    papers: list[PaperRecord],
    min_topic_distance: float = 0.55,
    min_mechanism_similarity: float = 0.02,
    top_k: int = 25,
) -> list[CandidateLink]:
    candidates: list[CandidateLink] = []
    for left, right in itertools.combinations(papers, 2):
        item = make_candidate(left, right)
        has_bridge = bool(item.bridge_mechanisms)
        if item.topic_distance >= min_topic_distance and (
            item.mechanism_similarity >= min_mechanism_similarity or has_bridge
        ):
            candidates.append(item)
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:top_k]
