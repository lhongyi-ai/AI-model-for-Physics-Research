from __future__ import annotations

from pathlib import Path
from typing import Any

from .io_utils import read_jsonl, write_json


def count_jsonl(path: str | Path) -> int:
    source = Path(path)
    if not source.exists():
        return 0
    return sum(1 for _ in read_jsonl(source))


def training_recipe(
    dataset_dir: str | Path,
    out_dir: str | Path,
    base_model: str = "physbert-or-bert-base-physics",
    embedding_dimension: int = 768,
) -> dict[str, Any]:
    dataset = Path(dataset_dir)
    output = Path(out_dir)
    train_path = dataset / "train.jsonl"
    validation_path = dataset / "validation.jsonl"
    test_path = dataset / "test.jsonl"
    return {
        "version": "v2.1",
        "base_model": base_model,
        "parameter_scale": "100M-150M",
        "embedding_dimension": embedding_dimension,
        "dataset": {
            "train": str(train_path.resolve()),
            "validation": str(validation_path.resolve()),
            "test": str(test_path.resolve()),
            "train_rows": count_jsonl(train_path),
            "validation_rows": count_jsonl(validation_path),
            "test_rows": count_jsonl(test_path),
        },
        "objective": {
            "primary": "contrastive same-physics retrieval",
            "positive_pairs": "same_physics",
            "hard_negatives": "hard_negative",
            "adjacent_pairs": "adjacent_not_same",
            "weak_pairs": "weak_same_physics_candidate with reduced weights",
        },
        "recommended_losses": [
            "CosineSimilarityLoss for target_similarity supervision",
            "MultipleNegativesRankingLoss for clean same_physics positives",
            "TripletLoss or margin loss for hard_negative mining"
        ],
        "evaluation": [
            "same_physics recall@k",
            "hard_negative separation accuracy",
            "topic-far mechanism-near retrieval rate",
            "retrospective discovery holdout"
        ],
        "output_model_dir": str(output.resolve()),
        "dry_run_command": "python scripts/train_same_physics_embedding.py --dataset-dir outputs/v2/training_dataset",
        "run_command": (
            "python scripts/train_same_physics_embedding.py --dataset-dir outputs/v2/training_dataset "
            "--output-dir models/same_physics_encoder_v2 --run"
        ),
    }


def write_training_manifest(
    dataset_dir: str | Path,
    out_dir: str | Path,
    base_model: str = "physbert-or-bert-base-physics",
) -> dict[str, Any]:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    recipe = training_recipe(dataset_dir, output, base_model=base_model)
    write_json(output / "training_manifest.json", recipe)
    return recipe

