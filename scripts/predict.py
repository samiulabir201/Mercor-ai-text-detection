#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src/ to path when running from repo root
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from ai_human_detector.inference_pipeline import predict_from_bundle  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained bundle.")
    parser.add_argument(
        "--test-path",
        type=str,
        required=True,
        help="Path to Mercor test.csv (must contain 'answer' and 'id' columns).",
    )
    parser.add_argument(
        "--bundle-path",
        type=str,
        required=True,
        help="Path to ai_human_detector_bundle_base.pkl.",
    )
    parser.add_argument(
        "--submission-path",
        type=str,
        default="submission.csv",
        help="Where to save the submission CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = predict_from_bundle(
        test_path=args.test_path,
        bundle_path=args.bundle_path,
        submission_path=args.submission_path,
    )
    print("\nInference finished.")
    print("Submission saved to:", summary["submission_path"])
    print("Prediction summary:", summary["prediction_summary"])


if __name__ == "__main__":
    main()
