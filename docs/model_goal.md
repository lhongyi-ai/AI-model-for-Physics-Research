# Model Goal

Build a hypothesis model that forces far-distance knowledge fusion while calibrating every proposed link against physics mechanisms.

The v1 objective is not to beat a strong LLM at brainstorming. The objective is to filter and structure ideas so that each generated hypothesis has:

- a source system and target system that are far in topic or citation space;
- an explicit bridge mechanism such as Hamiltonian, symmetry, universality class, order parameter, or material descriptor;
- evidence snippets from local papers;
- a falsifiable prediction;
- a validation path and failure risks;
- a score that can later be calibrated against random pairings.

## Why This Is Different

SciAgents-style graph traversal can find surprising paths, but random paths are not the same as forced physics fusion. This project defines a stricter target:

topic-far + mechanism-near + statistically calibrated.

That means a pair should be interesting only when the literature language is distant but the underlying physics has a reason to transfer.

## v1 Implementation

The current implementation is a runnable prototype:

1. Ingest local PDFs into `outputs/research_corpus/papers.jsonl`.
2. Detect mechanism and cluster tags from `config/mechanism_taxonomy.json`.
3. Generate candidate links with high topic distance and shared mechanism tags.
4. Calibrate candidates against a local null distribution of all paper pairs.
5. Write hypothesis cards to `outputs/research_corpus/cards`.
6. Write Zotero-compatible BibTeX to `zotero/references.bib`.

## v2 Research Upgrade

Replace the rule-based tagger with a contrastive embedding model:

- base encoder: PhysBERT or another BERT-base-size physics encoder, roughly 100M to 150M parameters;
- training data: physics papers, equations/descriptors, expert same-physics pairs, and hard negatives;
- generator: external 7B to 14B instruction LLM with RAG, not trained from scratch;
- scorer: random-pair null distribution plus false discovery rate control.

## v2 Implementation Status

The repository now has a runnable v2 scaffold:

1. `v2.0`: label schema, normalized training splits, and annotation queue.
2. `v2.1`: training manifest and optional SentenceTransformers fine-tuning script.
3. `v2.2`: four retrieval indexes and evidence-pack writer.
4. `v2.3`: matched-null calibration, confidence buckets, review queue, pairwise template, and optional ELO state.

Run it with:

```bash
python -m physics_hypothesis_model.cli v2-all
```

The main unresolved research work is not pipeline wiring. It is collecting enough expert-labeled pairs to fine-tune and evaluate the same-physics encoder.
