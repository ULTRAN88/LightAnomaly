"""Generate Kepler-only confusion matrices from saved LightAnomaly v3 scores.

The same explicit Kepler labels and thresholding logic as
``evaluate_kepler_algorithms.py`` are used. This script creates one PNG per
available scoring algorithm and a CSV of TN/FP/FN/TP counts.

Run from the project root:
    .venv/Scripts/python.exe generate_kepler_confusion_matrices.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from evaluate_kepler_algorithms import (
    DEFAULT_OUTPUT,
    DEFAULT_SCORES,
    evaluate_all,
    normalize_scores,
)


def generate_confusion_matrices(
    scores_path: Path = DEFAULT_SCORES,
    output_dir: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    """Write one confusion-matrix PNG per persisted scoring algorithm."""
    metrics_df, algorithms, labels = evaluate_all(scores_path, output_dir)
    metric_by_name = metrics_df.set_index("algorithm")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for algorithm, raw_scores in algorithms.items():
        threshold = float(metric_by_name.loc[algorithm, "threshold"])
        predictions = (normalize_scores(raw_scores) >= threshold).astype(int)
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()

        fig, ax = plt.subplots(figsize=(6, 5))
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Normal Kepler", "Planet / synthetic anomaly"],
        )
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",d")
        ax.set_title(f"Kepler-only confusion matrix\n{algorithm} | threshold={threshold:.6f}")
        fig.tight_layout()
        safe_name = "".join(char.lower() if char.isalnum() else "_" for char in algorithm).strip("_")
        fig.savefig(output_dir / f"confusion_matrix_{safe_name}.png", dpi=180)
        plt.close(fig)

        rows.append({
            "algorithm": algorithm, "threshold": threshold,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(metric_by_name.loc[algorithm, "precision"]),
            "recall": float(metric_by_name.loc[algorithm, "recall"]),
            "specificity": float(metric_by_name.loc[algorithm, "specificity"]),
            "f1": float(metric_by_name.loc[algorithm, "f1"]),
        })

    summary = pd.DataFrame(rows).sort_values("algorithm")
    summary.to_csv(output_dir / "kepler_confusion_matrix_metrics.csv", index=False, float_format="%.6f")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kepler-only confusion matrices.")
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = generate_confusion_matrices(args.scores, args.output_dir)
    print("\nKepler-only confusion matrices completed:")
    print(summary.to_string(index=False))
    print(f"\nOutputs: {args.output_dir}")


if __name__ == "__main__":
    main()
