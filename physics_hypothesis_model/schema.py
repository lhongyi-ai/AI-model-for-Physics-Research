from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PaperRecord:
    paper_id: str
    title: str
    authors: list[str]
    year: int | None
    source_path: str
    abstract: str
    text_sample: str
    clusters: list[str] = field(default_factory=list)
    mechanism_tags: list[str] = field(default_factory=list)
    tag_counts: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateLink:
    source_id: str
    target_id: str
    topic_distance: float
    mechanism_similarity: float
    cluster_distance: float
    score: float
    bridge_mechanisms: list[str]
    source_clusters: list[str]
    target_clusters: list[str]
    rationale: str
    empirical_p_value: float | None = None
    fdr_q_value: float | None = None
    null_percentile: float | None = None
    calibration_note: str | None = None
    descriptor_overlap: list[str] = field(default_factory=list)
    materials_overlap: list[str] = field(default_factory=list)
    index_scores: dict[str, float] = field(default_factory=dict)
    matched_nulls: dict[str, Any] = field(default_factory=dict)
    confidence_bucket: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceSnippet:
    paper_id: str
    title: str
    snippet: str
    matched_terms: list[str]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchObject:
    paper_id: str
    title: str
    abstract: str
    sections: list[dict[str, str]]
    concepts: list[str]
    equations: list[str]
    materials: list[str]
    mechanism_tags: list[str]
    citations: list[str]
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalIndexEntry:
    paper_id: str
    title: str
    space: str
    features: list[str]
    weights: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidencePack:
    pack_id: str
    source_id: str
    target_id: str
    candidate: dict[str, Any]
    retrieval_context: dict[str, list[EvidenceSnippet]]
    descriptor_table: dict[str, list[str]]
    calibration: dict[str, Any]
    counter_evidence: list[str]
    writer_prompt: str

    def to_json(self) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "candidate": self.candidate,
            "retrieval_context": {
                key: [item.to_json() for item in value]
                for key, value in self.retrieval_context.items()
            },
            "descriptor_table": self.descriptor_table,
            "calibration": self.calibration,
            "counter_evidence": self.counter_evidence,
            "writer_prompt": self.writer_prompt,
        }


@dataclass
class HypothesisCard:
    card_id: str
    source_id: str
    target_id: str
    hypothesis: str
    bridge_mechanisms: list[str]
    novelty_reason: str
    physics_calibration: str
    falsifiable_prediction: str
    suggested_validation: list[str]
    risks: list[str]
    evidence: list[EvidenceSnippet]
    scores: dict[str, float]

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence"] = [item.to_json() for item in self.evidence]
        return data


@dataclass
class ExpertReviewItem:
    review_id: str
    source_id: str
    target_id: str
    source_title: str
    target_title: str
    proposed_label: str
    mechanism_axes: list[str]
    evidence_status: str
    scores: dict[str, float]
    review_dimensions: list[str]
    instructions: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)
