# V2 Architecture

V2 turns the prototype into a repeatable same-physics hypothesis pipeline.

## Core Principle

LLM language is not the source of truth. The embedding model retrieves physics-near links, calibration estimates false-positive risk, and the LLM layer only turns an evidence pack into a readable hypothesis card.

## Milestones

### v2.0 Data Spec

Implemented files:

- `config/label_schema.json`
- `physics_hypothesis_model/labels.py`
- `physics_hypothesis_model/dataset_builder.py`
- `outputs/v2/training_dataset/`
- `outputs/v2/review_queue.jsonl`

Primary labels:

- `same_physics`
- `adjacent_not_same`
- `hard_negative`
- `weak_same_physics_candidate`

Auxiliary fields:

- `mechanism_axes`
- `evidence_status`
- `review_dimensions`

### v2.1 Model Training

Implemented files:

- `physics_hypothesis_model/embedding_training.py`
- `scripts/train_same_physics_embedding.py`
- `outputs/v2/model_training/training_manifest.json`
- `requirements-v2-optional.txt`

Current status:

- The training dataset and manifest are generated.
- The real 100M-150M encoder fine-tuning is optional and requires installing SentenceTransformers/Torch.
- The default code path does not download models or require an API key.

Recommended model:

- PhysBERT-like or BERT-base-size physics encoder
- roughly 100M-150M parameters
- 768-dimensional embeddings
- contrastive fine-tuning on same-physics positives, hard negatives, and adjacent-not-same pairs

### v2.2 RAG System

Implemented files:

- `physics_hypothesis_model/indexes.py`
- `physics_hypothesis_model/evidence_pack.py`
- `outputs/v2/indexes/`
- `outputs/v2/evidence_packs/`

Retrieval spaces:

- `topic_citation`
- `mechanism_embedding`
- `equation_descriptor`
- `materials_property`

Current status:

- Local JSON sparse indexes are used for a runnable prototype.
- Future dense retrieval can replace `mechanism_embedding` with PhysBERT embeddings in FAISS or Qdrant.

### v2.3 Calibration And Expert Review

Implemented files:

- `physics_hypothesis_model/calibration.py`
- `physics_hypothesis_model/review.py`
- `outputs/v2/calibration_report.json`
- `outputs/v2/pairwise_review_template.jsonl`
- `outputs/v2/elo_ratings.json`

Calibration backgrounds:

- `all_pairs`
- `year_matched`
- `cluster_matched`
- `topic_far_random`
- `topic_near_hard_negative`

Current status:

- Every v2 candidate receives empirical p-value, FDR q-value, null percentile, matched-null summaries, and confidence bucket.
- The local corpus is too small for strong FDR claims, so current candidates are expected to stay exploratory.
- ELO is included only as an optional expert-review layer, not as the main v2 metric.

## Main Command

```bash
python -m physics_hypothesis_model.cli v2-all
```

This command creates all v2 outputs under `outputs/v2`.

## Known Gaps

- The same-physics embedding model has not been fine-tuned yet.
- The local paper set is too small for statistically strong calibration.
- The descriptor/material extraction is heuristic and should later be replaced with structured parsers and materials databases.
- Zotero integration is currently BibTeX-compatible export, not a live Zotero Desktop sync.
