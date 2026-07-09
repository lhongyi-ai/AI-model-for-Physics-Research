# Training Data Plan

## Data Sources

- Local papers in `A few papers to reference`.
- arXiv physics papers for broad language coverage.
- Semantic Scholar metadata and citation graph for topic/citation distance.
- Materials datasets such as Materials Project, OQMD, AFLOW, NOMAD, COD, and SuperCon/SuperCon3D for structured material properties.
- Expert-labeled or expert-reviewed same-physics pairs.

## Labels

Use three labels rather than a binary setup:

- `same_physics`: same effective theory, symmetry, universality class, descriptor, or falsifiable mechanism.
- `adjacent_not_same`: same topic area but mechanism differs.
- `hard_negative`: lexically similar but physically wrong analogy.

The seed examples live in `data/seed_same_physics_pairs.jsonl`.

The v1 runnable export lives at `outputs/research_corpus/training_pairs.jsonl`. The v2 export lives at `outputs/v2/training_pairs.jsonl` and normalized split files live under `outputs/v2/training_dataset/`. They combine:

- manual seed labels;
- weakly labeled local candidate pairs;
- weights that downweight high-FDR candidates.

## V2 Label Schema

The machine-readable schema lives at `config/label_schema.json`. It keeps the three core labels but adds:

- `weak_same_physics_candidate` for low-weight bootstrapping rows;
- `mechanism_axes` so reviewers say why a pair is same or not same physics;
- `evidence_status` so training can separate expert labels from weak model-generated candidates;
- review dimensions for later expert ranking and optional ELO.

## Model Size

- v1: no trained neural model; rule-based prototype to validate data flow.
- v2: 100M to 150M parameter contrastive embedding model using PhysBERT-like initialization.
- v3: optional 0.5B to 1B materials/atomic scorer if structure/property prediction becomes central.

## RAG Design

Maintain separate retrieval spaces:

- topic/citation space;
- mechanism embedding space;
- equation/descriptor space;
- materials/property space.

Hypothesis generation should sample pairs that are far in topic/citation space but close in mechanism space.

The current v2 implementation writes local JSON indexes under `outputs/v2/indexes/`. These are deliberately simple and inspectable. Replace them with FAISS/Qdrant dense indexes after the same-physics encoder exists.

## Calibration Plan

The v1 implementation uses all local paper pairs as a tiny null background. This gives every candidate an empirical p-value, FDR q-value, and null percentile.

For serious experiments, replace the local null with matched random pairings:

- same publication era;
- similar citation degree;
- similar broad cluster frequency;
- different lexical/topic neighborhood;
- repeated over many random seeds.

The target metric is not just high novelty. The target metric is a low false-positive rate among topic-far, mechanism-near hypotheses.

## Dataset Scale Reality Check

"All papers on the web" is not a realistic first training dataset. V2 should instead use:

- a broad retrieval corpus for RAG and candidate generation;
- a much smaller, high-quality labeled pair dataset for contrastive training;
- matched random backgrounds for calibration;
- expert review for the highest-impact candidates.

The next useful target is 200-500 high-quality labeled pairs, then 2,000-10,000 weaker literature-supported or expert-reviewed pairs. Broad arXiv/Semantic Scholar crawling can come later for retrieval coverage, not as unfiltered labels.
