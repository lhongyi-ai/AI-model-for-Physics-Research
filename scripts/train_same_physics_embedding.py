from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physics_hypothesis_model.embedding_training import write_training_manifest  # noqa: E402
from physics_hypothesis_model.io_utils import read_jsonl  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    return list(read_jsonl(path)) if path.exists() else []


def run_sentence_transformer_training(args: argparse.Namespace) -> None:
    try:
        from sentence_transformers import InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers and torch are required for --run. "
            "Install the optional v2 training dependencies first."
        ) from exc

    train_rows = load_rows(Path(args.dataset_dir) / "train.jsonl")
    if not train_rows:
        raise SystemExit("No training rows found.")

    model = SentenceTransformer(args.base_model)
    examples = [
        InputExample(
            texts=[row["left_text"], row["right_text"]],
            label=float(row["target_similarity"]) * float(row.get("weight", 1.0)),
        )
        for row in train_rows
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.CosineSimilarityLoss(model)
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        output_path=args.output_dir,
        show_progress_bar=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or dry-run the v2 same-physics embedding model.")
    parser.add_argument("--dataset-dir", default="outputs/v2/training_dataset")
    parser.add_argument("--output-dir", default="outputs/v2/model_training")
    parser.add_argument("--base-model", default="physbert-or-bert-base-physics")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--run", action="store_true", help="Actually train with sentence-transformers.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    manifest = write_training_manifest(args.dataset_dir, args.output_dir, base_model=args.base_model)
    if not args.run:
        print("Dry run complete. Training manifest:")
        print(manifest)
        return
    run_sentence_transformer_training(args)


if __name__ == "__main__":
    main()
