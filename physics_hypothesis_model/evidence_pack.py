from __future__ import annotations

from pathlib import Path

from .indexes import paper_features
from .io_utils import write_json
from .rag import sentence_split
from .schema import CandidateLink, EvidencePack, EvidenceSnippet, PaperRecord
from .taxonomy import tag_label


def snippets_for_terms(
    paper: PaperRecord,
    terms: list[str],
    limit: int = 3,
) -> list[EvidenceSnippet]:
    lowered_terms = sorted({term.lower() for term in terms if term})
    if not lowered_terms:
        return []
    ranked: list[tuple[int, str, list[str]]] = []
    for sentence in sentence_split(f"{paper.abstract} {paper.text_sample}"):
        lower = sentence.lower()
        matched = [term for term in lowered_terms if term in lower]
        if matched:
            ranked.append((len(matched), sentence, matched))
    ranked.sort(key=lambda item: (-item[0], len(item[1])))
    return [
        EvidenceSnippet(
            paper_id=paper.paper_id,
            title=paper.title,
            snippet=sentence[:700],
            matched_terms=matched,
        )
        for _, sentence, matched in ranked[:limit]
    ]


def context_for_space(
    source: PaperRecord,
    target: PaperRecord,
    space: str,
    extra_terms: list[str] | None = None,
    limit_per_paper: int = 2,
) -> list[EvidenceSnippet]:
    terms = sorted(
        set(paper_features(source, space))
        & set(paper_features(target, space))
        | set(extra_terms or [])
    )
    return snippets_for_terms(source, terms, limit_per_paper) + snippets_for_terms(target, terms, limit_per_paper)


def calibration_dict(candidate: CandidateLink) -> dict:
    return {
        "empirical_p_value": candidate.empirical_p_value,
        "fdr_q_value": candidate.fdr_q_value,
        "null_percentile": candidate.null_percentile,
        "confidence_bucket": candidate.confidence_bucket,
        "matched_nulls": candidate.matched_nulls,
        "calibration_note": candidate.calibration_note,
    }


def counter_evidence(candidate: CandidateLink) -> list[str]:
    notes: list[str] = []
    if not candidate.bridge_mechanisms:
        notes.append("No explicit shared mechanism tag was found; this may be a topic artifact.")
    if not candidate.descriptor_overlap:
        notes.append("No equation/descriptor overlap was found in the local text sample.")
    if candidate.fdr_q_value is not None and candidate.fdr_q_value > 0.25:
        notes.append("The local FDR estimate is high, so this should be treated as exploratory.")
    if candidate.cluster_distance < 0.2:
        notes.append("The pair is not very far in broad cluster space; novelty may be limited.")
    return notes or ["No strong counter-evidence was found by the local heuristic checks."]


def writer_prompt(candidate: CandidateLink, source: PaperRecord, target: PaperRecord) -> str:
    bridges = ", ".join(tag_label(tag) for tag in candidate.bridge_mechanisms) or "weak shared signal"
    descriptors = ", ".join(candidate.descriptor_overlap) or "none found"
    materials = ", ".join(candidate.materials_overlap) or "none found"
    return (
        "Write a hypothesis card from the evidence pack only. Do not invent evidence.\n"
        f"Source system/paper: {source.title}\n"
        f"Target system/paper: {target.title}\n"
        f"Bridge mechanisms: {bridges}\n"
        f"Descriptor overlap: {descriptors}\n"
        f"Materials/property overlap: {materials}\n"
        f"Calibration: p={candidate.empirical_p_value}, q={candidate.fdr_q_value}, "
        f"percentile={candidate.null_percentile}, bucket={candidate.confidence_bucket}\n"
        "Required sections: hypothesis, why novel, mechanism bridge, falsifiable prediction, "
        "validation experiment or calculation, risks, references."
    )


def make_evidence_pack(candidate: CandidateLink, papers: list[PaperRecord], index: int) -> EvidencePack:
    paper_by_id = {paper.paper_id: paper for paper in papers}
    source = paper_by_id[candidate.source_id]
    target = paper_by_id[candidate.target_id]
    mechanism_terms = [tag_label(tag) for tag in candidate.bridge_mechanisms]
    retrieval_context = {
        "topic_citation": context_for_space(source, target, "topic_citation", limit_per_paper=1),
        "mechanism_embedding": context_for_space(source, target, "mechanism_embedding", mechanism_terms),
        "equation_descriptor": context_for_space(source, target, "equation_descriptor", candidate.descriptor_overlap),
        "materials_property": context_for_space(source, target, "materials_property", candidate.materials_overlap),
    }
    return EvidencePack(
        pack_id=f"evidence_pack_{index:04d}_{candidate.source_id}__{candidate.target_id}",
        source_id=source.paper_id,
        target_id=target.paper_id,
        candidate=candidate.to_json(),
        retrieval_context=retrieval_context,
        descriptor_table={
            "bridge_mechanisms": mechanism_terms,
            "descriptor_overlap": candidate.descriptor_overlap,
            "materials_overlap": candidate.materials_overlap,
        },
        calibration=calibration_dict(candidate),
        counter_evidence=counter_evidence(candidate),
        writer_prompt=writer_prompt(candidate, source, target),
    )


def write_evidence_packs(
    candidates: list[CandidateLink],
    papers: list[PaperRecord],
    out_dir: str | Path,
    limit: int = 20,
) -> list[EvidencePack]:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    for old_file in output.glob("evidence_pack_*.json"):
        old_file.unlink()
    packs = [
        make_evidence_pack(candidate, papers, index)
        for index, candidate in enumerate(candidates[:limit], start=1)
    ]
    for pack in packs:
        write_json(output / f"{pack.pack_id}.json", pack.to_json())
    write_json(output / "evidence_pack_index.json", [pack.to_json() for pack in packs])
    return packs

