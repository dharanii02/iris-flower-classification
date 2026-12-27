import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "models" / "iris_knn.joblib"


def load_model():
    if not MODEL_PATH.exists():
        print(f"Model file not found at {MODEL_PATH}.")
        print("Run `python train_and_evaluate.py` first to train and save it.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def read_interactive(feature_names):
    values = []
    print("Enter Iris measurements in cm:")
    for name in feature_names:
        raw = input(f"  {name}: ").strip()
        values.append(float(raw))
    return values


def main():
    parser = argparse.ArgumentParser(description="Predict Iris species using the saved KNN pipeline.")
    parser.add_argument("--sepal-length", type=float)
    parser.add_argument("--sepal-width", type=float)
    parser.add_argument("--petal-length", type=float)
    parser.add_argument("--petal-width", type=float)
    args = parser.parse_args()

    bundle = load_model()
    pipeline = bundle["pipeline"]
    feature_names = bundle["feature_names"]
    class_names = bundle["class_names"]

    provided = [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]
    if all(v is not None for v in provided):
        values = provided
    elif any(v is not None for v in provided):
        parser.error("Provide all four measurements or none (for interactive mode).")
    else:
        values = read_interactive(feature_names)

    sample = pd.DataFrame([values], columns=feature_names)
    pred_idx = int(pipeline.predict(sample)[0])
    probs = pipeline.predict_proba(sample)[0]

    print(f"\nPredicted species: {class_names[pred_idx]}")
    print("Neighbor vote breakdown:")
    for cls, p in zip(class_names, probs):
        print(f"  {cls:11s}: {p:.1%}")


if __name__ == "__main__":
    main()
