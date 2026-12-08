"""Print one predicted digit (0–9) for an image of an isolated handwritten digit."""

import argparse
from pathlib import Path
import sys

import joblib
from PIL import Image

from digit_data import preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    root = Path(__file__).resolve().parent
    optimized = root / "optimized" / "digit_model.joblib"
    default = optimized if optimized.is_file() else root / "results" / "digit_model.joblib"
    parser.add_argument("--model", type=Path, default=default)
    args = parser.parse_args()
    try:
        features = preprocess(args.image)
        model = joblib.load(args.model)
        digit = int(model.predict(features.reshape(1, -1))[0])
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        print(f"Prediction failed: {error}", file=sys.stderr)
        return 2
    print(digit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
