from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


RESULTS_DIR = Path("Results")

ROC_FILES = {
    "Full Pipeline":
        RESULTS_DIR / "roc_scores_full_pipeline.csv",

    "Autoencoder":
        RESULTS_DIR / "roc_scores_autoencoder.csv",

    "KNN":
        RESULTS_DIR / "roc_scores_knn.csv",

    "Isolation Forest":
        RESULTS_DIR / "roc_scores_isolation_forest.csv",

    "CNN":
        RESULTS_DIR / "roc_scores_cnn.csv",

    "CNN + BiLSTM":
        RESULTS_DIR / "roc_scores_cnn_bilstm.csv",

    "CNN + Transformer":
        RESULTS_DIR / "roc_scores_cnn_transformer.csv",

    "Statistical Baseline":
        RESULTS_DIR / "roc_scores_statistical.csv",
}


OUTPUT_DIR = RESULTS_DIR / "paper_figures"
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def load_scores(path):
    if not path.exists():
        return None

    df = pd.read_csv(path)

    required = {
        "y_true",
        "score",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path} is missing columns: {missing}"
        )

    df = df[
        ["y_true", "score"]
    ].dropna()

    if df.empty:
        raise ValueError(
            f"{path} contains no valid rows."
        )

    y_true = df["y_true"].astype(int).to_numpy()
    scores = df["score"].astype(float).to_numpy()

    unique_labels = set(y_true.tolist())

    if not unique_labels.issuperset({0, 1}):
        raise ValueError(
            f"{path} must contain both class 0 and class 1."
        )

    return y_true, scores


def main():

    plt.figure(
        figsize=(9, 7)
    )

    plotted = 0

    for name, path in ROC_FILES.items():

        result = load_scores(path)

        if result is None:
            print(
                f"[SKIP] {name}: {path} not found"
            )
            continue

        y_true, scores = result

        fpr, tpr, thresholds = roc_curve(
            y_true,
            scores,
        )

        roc_auc = auc(
            fpr,
            tpr,
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC = {roc_auc:.4f})",
        )

        print(
            f"{name:25s} "
            f"AUC = {roc_auc:.4f} "
            f"N = {len(y_true):,}"
        )

        plotted += 1

    if plotted == 0:
        raise RuntimeError(
            "No ROC score files were found.\n\n"
            "Run the evaluation first and save per-sample "
            "y_true + anomaly scores."
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        label="Random classifier (AUC = 0.5000)",
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "Receiver Operating Characteristic Curves"
    )

    plt.xlim(
        0,
        1,
    )

    plt.ylim(
        0,
        1.02,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend(
        loc="lower right",
        fontsize=9,
    )

    plt.tight_layout()

    png_path = (
        OUTPUT_DIR /
        "Figure_ROC_Curves.png"
    )

    pdf_path = (
        OUTPUT_DIR /
        "Figure_ROC_Curves.pdf"
    )

    plt.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close()

    print()
    print(
        f"[+] PNG: {png_path}"
    )
    print(
        f"[+] PDF: {pdf_path}"
    )


if __name__ == "__main__":
    main()