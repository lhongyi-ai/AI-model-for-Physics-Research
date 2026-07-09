from __future__ import annotations

import itertools
from collections import Counter
from statistics import mean

from .distance import make_candidate
from .schema import CandidateLink, PaperRecord


def all_pair_background(papers: list[PaperRecord]) -> list[CandidateLink]:
    return [make_candidate(left, right) for left, right in itertools.combinations(papers, 2)]


def empirical_p_value(score: float, null_scores: list[float]) -> float:
    if not null_scores:
        return 1.0
    more_extreme = sum(1 for item in null_scores if item >= score)
    return (more_extreme + 1) / (len(null_scores) + 1)


def percentile(score: float, null_scores: list[float]) -> float:
    if not null_scores:
        return 0.0
    return sum(1 for item in null_scores if item <= score) / len(null_scores)


def summarize_null(score: float, links: list[CandidateLink]) -> dict:
    scores = [item.score for item in links]
    if not scores:
        return {
            "n": 0,
            "empirical_p_value": 1.0,
            "null_percentile": 0.0,
            "mean_score": 0.0,
        }
    return {
        "n": len(scores),
        "empirical_p_value": round(empirical_p_value(score, scores), 4),
        "null_percentile": round(percentile(score, scores), 4),
        "mean_score": round(mean(scores), 4),
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    if not p_values:
        return []

    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    m = len(indexed)
    q_values = [1.0] * m
    running_min = 1.0

    for rank_from_end, (original_index, p_value) in enumerate(reversed(indexed), start=1):
        rank = m - rank_from_end + 1
        adjusted = min(1.0, p_value * m / rank)
        running_min = min(running_min, adjusted)
        q_values[original_index] = running_min
    return q_values


def confidence_bucket(q_value: float, null_percentile_value: float) -> str:
    if q_value <= 0.10 and null_percentile_value >= 0.80:
        return "high"
    if q_value <= 0.25 and null_percentile_value >= 0.65:
        return "medium"
    return "exploratory"


def paper_year(paper: PaperRecord | None) -> int | None:
    return paper.year if paper and paper.year else None


def link_years(link: CandidateLink, paper_by_id: dict[str, PaperRecord]) -> list[int]:
    years = [paper_year(paper_by_id.get(link.source_id)), paper_year(paper_by_id.get(link.target_id))]
    return [year for year in years if year is not None]


def link_cluster_set(link: CandidateLink) -> set[str]:
    return set(link.source_clusters) | set(link.target_clusters)


def matched_backgrounds(
    candidate: CandidateLink,
    null_links: list[CandidateLink],
    paper_by_id: dict[str, PaperRecord],
) -> dict[str, list[CandidateLink]]:
    candidate_years = link_years(candidate, paper_by_id)
    candidate_clusters = link_cluster_set(candidate)
    candidate_mid_year = mean(candidate_years) if candidate_years else None

    year_matched: list[CandidateLink] = []
    if candidate_mid_year is not None:
        for link in null_links:
            years = link_years(link, paper_by_id)
            if years and abs(mean(years) - candidate_mid_year) <= 3:
                year_matched.append(link)

    cluster_matched = [
        link
        for link in null_links
        if candidate_clusters and link_cluster_set(link) & candidate_clusters
    ]
    topic_far_random = [
        link
        for link in null_links
        if link.topic_distance >= max(0.55, candidate.topic_distance - 0.05)
    ]
    topic_near_hard_negative = [
        link
        for link in null_links
        if link.topic_distance <= 0.55 and link.mechanism_similarity <= 0.05 and not link.bridge_mechanisms
    ]

    return {
        "all_pairs": null_links,
        "year_matched": year_matched or null_links,
        "cluster_matched": cluster_matched or null_links,
        "topic_far_random": topic_far_random or null_links,
        "topic_near_hard_negative": topic_near_hard_negative or null_links,
    }


def calibrate_candidates(
    candidates: list[CandidateLink],
    papers: list[PaperRecord],
    background: list[CandidateLink] | None = None,
    use_matched_nulls: bool = True,
) -> list[CandidateLink]:
    if not candidates:
        return []

    null_links = background if background is not None else all_pair_background(papers)
    paper_by_id = {paper.paper_id: paper for paper in papers}
    null_scores = [item.score for item in null_links]
    p_values = [empirical_p_value(candidate.score, null_scores) for candidate in candidates]
    q_values = benjamini_hochberg(p_values)

    for candidate, p_value, q_value in zip(candidates, p_values, q_values, strict=True):
        candidate.empirical_p_value = round(p_value, 4)
        candidate.fdr_q_value = round(q_value, 4)
        candidate.null_percentile = round(percentile(candidate.score, null_scores), 4)
        candidate.confidence_bucket = confidence_bucket(candidate.fdr_q_value, candidate.null_percentile)
        if use_matched_nulls:
            backgrounds = matched_backgrounds(candidate, null_links, paper_by_id)
            candidate.matched_nulls = {
                name: summarize_null(candidate.score, links)
                for name, links in backgrounds.items()
            }
        candidate.calibration_note = (
            "Empirical calibration compares the candidate score against local null backgrounds. "
            "V2 records all-pair, year-matched, cluster-matched, topic-far, and topic-near hard-negative nulls; "
            "large-corpus experiments should replace these local samples with many random seeds."
        )
    return candidates


def calibration_report(candidates: list[CandidateLink]) -> dict:
    buckets = Counter(candidate.confidence_bucket or "uncalibrated" for candidate in candidates)
    labels = {
        "total_candidates": len(candidates),
        "confidence_buckets": dict(sorted(buckets.items())),
        "median_q_value": None,
        "median_null_percentile": None,
    }
    q_values = sorted(
        candidate.fdr_q_value
        for candidate in candidates
        if candidate.fdr_q_value is not None
    )
    percentiles = sorted(
        candidate.null_percentile
        for candidate in candidates
        if candidate.null_percentile is not None
    )
    if q_values:
        labels["median_q_value"] = q_values[len(q_values) // 2]
    if percentiles:
        labels["median_null_percentile"] = percentiles[len(percentiles) // 2]
    return labels
