from __future__ import annotations

import re

from .schema import EvidenceSnippet, PaperRecord
from .taxonomy import tag_label


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if len(part.strip()) > 40]


def evidence_for_terms(papers: list[PaperRecord], paper_ids: list[str], tags: list[str], limit: int = 4) -> list[EvidenceSnippet]:
    paper_by_id = {paper.paper_id: paper for paper in papers}
    base_terms = [tag_label(tag).lower() for tag in tags]
    terms = base_terms + [term.replace(" ", "-") for term in base_terms]
    terms = sorted({term for term in terms if term})
    evidence: list[EvidenceSnippet] = []

    for paper_id in paper_ids:
        paper = paper_by_id.get(paper_id)
        if not paper:
            continue
        sentences = sentence_split(f"{paper.abstract} {paper.text_sample}")
        ranked: list[tuple[int, str, list[str]]] = []
        for sentence in sentences:
            lower = sentence.lower()
            matched = [term for term in terms if term in lower]
            if matched:
                ranked.append((len(matched), sentence, matched))
        ranked.sort(key=lambda item: (-item[0], len(item[1])))
        for _, sentence, matched in ranked[: max(1, limit // 2)]:
            evidence.append(
                EvidenceSnippet(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    snippet=sentence[:700],
                    matched_terms=matched,
                )
            )

    return evidence[:limit]
