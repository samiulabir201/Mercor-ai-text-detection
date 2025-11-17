#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src/ to path when running from repo root
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from ai_human_detector.training_pipeline import TrainingConfig, train_and_save_bundle  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AI vs human detector.")
    parser.add_argument(
        "--train-path",
        type=str,
        required=True,
        help="Path to training CSV (must contain 'answer' and 'is_cheating' columns).",
    )
    parser.add_argument(
        "--test-path",
        type=str,
        default=None,
        help="Path to Mercor test.csv. Required if --no-generate-submission is not set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=10,
        help="Number of stratified K-folds.",
    )
    parser.add_argument(
        "--bundle-output-path",
        type=str,
        default="ai_human_detector_bundle_base.pkl",
        help="Where to save the trained model bundle.",
    )
    parser.add_argument(
        "--submission-output-path",
        type=str,
        default="submission_owner_safe_topic_free_local_base.csv",
        help="Where to save the submission CSV.",
    )
    parser.add_argument(
        "--no-generate-submission",
        action="store_true",
        help="If set, do not generate a submission file during training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainingConfig(
        train_path=args.train_path,
        test_path=args.test_path,
        generate_submission=not args.no_generate_submission,
        seed=args.seed,
        n_splits=args.n_splits,
        bundle_output_path=args.bundle_output_path,
        submission_output_path=args.submission_output_path,
    )
    summary = train_and_save_bundle(cfg)
    print("\nTraining finished.")
    print("Bundle saved to:", summary["bundle_path"])
    if summary["submission_path"]:
        print("Submission saved to:", summary["submission_path"])
    print("Best OOF AUC:", summary["best_oof_auc"])
    print("Weights:", summary["weights"])


if __name__ == "__main__":
    main()
