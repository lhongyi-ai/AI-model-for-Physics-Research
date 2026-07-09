# Physics Hypothesis Model

This repository is a runnable implementation of the plan:

Build a model that forces far-distance knowledge fusion and then calibrates the proposed links using physics mechanisms.

## What It Does Now

- Reads the local PDF folder.
- Converts papers into structured JSONL.
- Tags each paper by clusters such as AI methods, physics mechanisms, materials chemistry, and evaluation.
- Generates candidate paper pairs that are topic-far but mechanism-near.
- Calibrates candidate scores against a local null distribution and reports empirical p-values/FDR q-values.
- Exports contrastive training pairs for a future same-physics embedding model.
- Writes hypothesis cards with evidence snippets, predictions, validation steps, and risks.
- Writes a Zotero-compatible BibTeX file.

## V2 Adds

- `v2.0` data spec: machine-readable label schema, normalized contrastive pairs, train/validation/test splits, and expert annotation queue.
- `v2.1` model scaffold: a 100M-150M PhysBERT/BERT-base-size same-physics embedding training manifest plus an optional SentenceTransformers training script.
- `v2.2` RAG system: four local retrieval spaces for topic/citation, mechanism, equation/descriptor, and materials/property evidence.
- `v2.3` calibration and review: matched-null calibration fields, confidence buckets, review queue, pairwise review template, and optional ELO rating state.

## Quick Start

```bash
python -m physics_hypothesis_model.cli all
```

Outputs:

- `outputs/research_corpus/papers.jsonl`
- `outputs/research_corpus/candidates.jsonl`
- `outputs/research_corpus/training_pairs.jsonl`
- `outputs/research_corpus/cards/`
- `zotero/references.bib`

## V2 Quick Start

```bash
python -m physics_hypothesis_model.cli v2-all
```

V2 outputs:

- `outputs/v2/papers.jsonl`
- `outputs/v2/candidates.jsonl`
- `outputs/v2/training_pairs.jsonl`
- `outputs/v2/training_dataset/`
- `outputs/v2/model_training/training_manifest.json`
- `outputs/v2/indexes/`
- `outputs/v2/evidence_packs/`
- `outputs/v2/review_queue.jsonl`
- `outputs/v2/calibration_report.json`
- `outputs/v2/v2_run_summary.json`

To dry-run the future neural training step:

```bash
python scripts/train_same_physics_embedding.py --dataset-dir outputs/v2/training_dataset
```

To actually fine-tune with SentenceTransformers later, install `requirements-v2-optional.txt` and pass `--run`.

## Smoke Test

```bash
python scripts/run_smoke_test.py
```

## Important Limitation

The current version is still a rule-based/local-data prototype. It proves the data flow and research interface, but the same-physics encoder is not trained yet. The next research step is to add hundreds of expert-labeled same-physics and hard-negative pairs, then fine-tune a PhysBERT-like encoder and replace the local sparse mechanism index with dense embeddings.
