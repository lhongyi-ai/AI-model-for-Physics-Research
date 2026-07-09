from __future__ import annotations

import json
from pathlib import Path

from .rag import evidence_for_terms
from .schema import CandidateLink, HypothesisCard, PaperRecord
from .taxonomy import tag_label


def make_card(candidate: CandidateLink, papers: list[PaperRecord], index: int) -> HypothesisCard:
    paper_by_id = {paper.paper_id: paper for paper in papers}
    source = paper_by_id[candidate.source_id]
    target = paper_by_id[candidate.target_id]
    bridge_labels = [tag_label(tag) for tag in candidate.bridge_mechanisms[:6]]
    bridge_text = ", ".join(bridge_labels) if bridge_labels else "a weak shared mechanism signal"
    evidence = evidence_for_terms(papers, [source.paper_id, target.paper_id], candidate.bridge_mechanisms)

    hypothesis = (
        f"Although '{source.title}' and '{target.title}' sit far apart in topic space, "
        f"they may support a transferable research hypothesis through {bridge_text}."
    )
    novelty_reason = (
        "The pair is prioritized because lexical/topic overlap is low while the mechanism tags overlap. "
        "This is the intended far-distance fusion signal."
    )
    calibration_suffix = ""
    if candidate.empirical_p_value is not None:
        calibration_suffix = (
            f" Empirical p-value={candidate.empirical_p_value:.4f}, "
            f"FDR q-value={candidate.fdr_q_value:.4f}, "
            f"null percentile={candidate.null_percentile:.4f}."
        )
    has_physics_bridge = any(
        tag.startswith("physics_mechanism:") or tag.startswith("materials_chemistry:")
        for tag in candidate.bridge_mechanisms
    )
    if has_physics_bridge:
        physics_calibration = (
            "Before treating the link as real, compare the effective Hamiltonian, relevant symmetry, "
            "order parameter, dimensionality, energy scales, material descriptors, and observable consequences."
            + calibration_suffix
        )
    else:
        physics_calibration = (
            "Before treating the link as real, compare the validation setup, evidence standard, baseline, "
            "failure mode, and whether the methodological lesson transfers to physics hypothesis discovery."
            + calibration_suffix
        )
    falsifiable_prediction = (
        f"If the bridge mechanism ({bridge_text}) is genuine, then an intervention or descriptor used in the source "
        "system should predict a measurable trend in the target system better than a topic-only baseline."
    )
    suggested_validation = [
        "Run literature RAG to collect direct evidence and counterexamples for the bridge mechanism.",
        "Ask a domain expert to label whether this is same-physics, adjacent-physics, or false analogy.",
        "Compare the link score against random paper pairings with matched publication year and cluster frequency.",
        "Design one minimal calculation, database query, or experiment that could falsify the proposed transfer.",
    ]
    risks = [
        "Shared vocabulary may still hide different microscopic physics.",
        "The current prototype uses rule-based tags, so it should be replaced by contrastive embeddings for serious use.",
        "A plausible hypothesis card is not evidence of correctness until it survives falsification.",
    ]
    if candidate.fdr_q_value is not None:
        if candidate.fdr_q_value <= 0.1:
            risks.append("Current local-null calibration flags this as comparatively strong, but the corpus is still tiny.")
        elif candidate.fdr_q_value <= 0.25:
            risks.append("Current local-null calibration is suggestive rather than decisive.")
        else:
            risks.append("Current local-null calibration indicates high false-positive risk.")

    return HypothesisCard(
        card_id=f"hypothesis_{index:03d}_{source.paper_id}__{target.paper_id}",
        source_id=source.paper_id,
        target_id=target.paper_id,
        hypothesis=hypothesis,
        bridge_mechanisms=candidate.bridge_mechanisms,
        novelty_reason=novelty_reason,
        physics_calibration=physics_calibration,
        falsifiable_prediction=falsifiable_prediction,
        suggested_validation=suggested_validation,
        risks=risks,
        evidence=evidence,
        scores={
            "topic_distance": candidate.topic_distance,
            "mechanism_similarity": candidate.mechanism_similarity,
            "cluster_distance": candidate.cluster_distance,
            "score": candidate.score,
            "empirical_p_value": candidate.empirical_p_value if candidate.empirical_p_value is not None else 1.0,
            "fdr_q_value": candidate.fdr_q_value if candidate.fdr_q_value is not None else 1.0,
            "null_percentile": candidate.null_percentile if candidate.null_percentile is not None else 0.0,
        },
    )


def card_to_markdown(card: HypothesisCard, papers: list[PaperRecord]) -> str:
    paper_by_id = {paper.paper_id: paper for paper in papers}
    source = paper_by_id[card.source_id]
    target = paper_by_id[card.target_id]
    bridges = ", ".join(tag_label(tag) for tag in card.bridge_mechanisms) or "weak shared mechanism signal"
    lines = [
        f"# {card.card_id}",
        "",
        "## Pair",
        f"- Source: {source.title}",
        f"- Target: {target.title}",
        f"- Bridge mechanisms: {bridges}",
        "",
        "## Hypothesis",
        card.hypothesis,
        "",
        "## Why Novel",
        card.novelty_reason,
        "",
        "## Physics Calibration",
        card.physics_calibration,
        "",
        "## Falsifiable Prediction",
        card.falsifiable_prediction,
        "",
        "## Suggested Validation",
    ]
    lines.extend(f"- {item}" for item in card.suggested_validation)
    lines.extend(["", "## Risks"])
    lines.extend(f"- {item}" for item in card.risks)
    lines.extend(["", "## Scores"])
    for key, value in card.scores.items():
        lines.append(f"- {key}: {value:.4f}")
    lines.extend(["", "## Evidence"])
    if card.evidence:
        for item in card.evidence:
            lines.append(f"- {item.title}: {item.snippet}")
    else:
        lines.append("- No mechanism-specific evidence snippet found in the local text sample.")
    lines.append("")
    return "\n".join(lines)


def write_cards(cards: list[HypothesisCard], papers: list[PaperRecord], out_dir: str | Path) -> None:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    for old_file in output.glob("hypothesis_*.*"):
        if old_file.suffix in {".json", ".md"}:
            old_file.unlink()
    index_file = output / "cards_index.json"
    if index_file.exists():
        index_file.unlink()
    for card in cards:
        (output / f"{card.card_id}.json").write_text(
            json.dumps(card.to_json(), ensure_ascii=True, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (output / f"{card.card_id}.md").write_text(card_to_markdown(card, papers), encoding="utf-8")
