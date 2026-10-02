from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# OUTPUT
# ============================================================

OUT_DIR = Path("Results") / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LATEST EVALUATION RESULTS
# ============================================================

DATA = pd.DataFrame([
    {
        "Algorithm": "Statistical Baseline",
        "ROC_AUC": 0.9594,
        "Average_Precision": 0.9438,
        "Precision_100": 0.5800,
        "Precision_1000": 0.9120,
        "F1_100": 0.0046,
        "Lift": 1.9,
    },
    {
        "Algorithm": "Isolation Forest",
        "ROC_AUC": 0.9436,
        "Average_Precision": 0.6894,
        "Precision_100": 0.2000,
        "Precision_1000": 0.5980,
        "F1_100": 0.0016,
        "Lift": 5.2,
    },
    {
        "Algorithm": "CNN + Transformer",
        "ROC_AUC": 0.9143,
        "Average_Precision": 0.8639,
        "Precision_100": 0.5400,
        "Precision_1000": 0.6910,
        "F1_100": 0.0043,
        "Lift": 1.7,
    },
    {
        "Algorithm": "CNN Only",
        "ROC_AUC": 0.9026,
        "Average_Precision": 0.8357,
        "Precision_100": 0.5000,
        "Precision_1000": 0.6940,
        "F1_100": 0.0040,
        "Lift": 1.7,
    },
    {
        "Algorithm": "KNN Only",
        "ROC_AUC": 0.8983,
        "Average_Precision": 0.6096,
        "Precision_100": 0.1500,
        "Precision_1000": 0.2970,
        "F1_100": 0.0012,
        "Lift": 4.6,
    },
    {
        "Algorithm": "CNN + BiLSTM",
        "ROC_AUC": 0.8939,
        "Average_Precision": 0.8383,
        "Precision_100": 0.5300,
        "Precision_1000": 0.7420,
        "F1_100": 0.0042,
        "Lift": 1.7,
    },
    {
        "Algorithm": "Full Pipeline",
        "ROC_AUC": 0.8511,
        "Average_Precision": 0.6586,
        "Precision_100": 0.1700,
        "Precision_1000": 0.4870,
        "F1_100": 0.0014,
        "Lift": 5.0,
    },
    {
        "Algorithm": "Autoencoder Only",
        "ROC_AUC": 0.8492,
        "Average_Precision": 0.6623,
        "Precision_100": 0.2300,
        "Precision_1000": 0.5660,
        "F1_100": 0.0018,
        "Lift": 5.0,
    },
])


# ============================================================
# HELPER
# ============================================================

def save_figure(fig, filename):
    png_path = OUT_DIR / f"{filename}.png"
    pdf_path = OUT_DIR / f"{filename}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def horizontal_bar(
    column,
    title,
    xlabel,
    filename,
    xlim=None,
    decimals=4,
):
    df = DATA.sort_values(
        column,
        ascending=True,
    )

    fig = plt.figure(
        figsize=(10, 6)
    )

    y = np.arange(len(df))

    plt.barh(
        y,
        df[column],
    )

    plt.yticks(
        y,
        df["Algorithm"],
    )

    plt.xlabel(xlabel)
    plt.ylabel("Algorithm")
    plt.title(title)

    if xlim is not None:
        plt.xlim(*xlim)

    plt.grid(
        axis="x",
        alpha=0.25,
    )

    for i, value in enumerate(df[column]):
        plt.text(
            value + (xlim[1] * 0.01 if xlim else 0.01),
            i,
            f"{value:.{decimals}f}",
            va="center",
            fontsize=9,
        )

    save_figure(
        fig,
        filename,
    )


# ============================================================
# FIGURE 1 — ROC-AUC COMPARISON
# ============================================================

horizontal_bar(
    column="ROC_AUC",
    title="Algorithm Comparison: ROC-AUC",
    xlabel="ROC-AUC",
    filename="Figure_1_ROC_AUC",
    xlim=(0, 1),
    decimals=4,
)


# ============================================================
# FIGURE 2 — AVERAGE PRECISION
# ============================================================

horizontal_bar(
    column="Average_Precision",
    title="Algorithm Comparison: Average Precision",
    xlabel="Average Precision",
    filename="Figure_2_Average_Precision",
    xlim=(0, 1),
    decimals=4,
)


# ============================================================
# FIGURE 3 — PRECISION@K
# ============================================================

x = np.arange(
    len(DATA)
)

width = 0.36

fig = plt.figure(
    figsize=(11, 6)
)

plt.bar(
    x - width / 2,
    DATA["Precision_100"],
    width,
    label="Precision@100",
)

plt.bar(
    x + width / 2,
    DATA["Precision_1000"],
    width,
    label="Precision@1000",
)

plt.xticks(
    x,
    DATA["Algorithm"],
    rotation=25,
    ha="right",
)

plt.ylabel("Precision")
plt.xlabel("Algorithm")
plt.title("Algorithm Comparison: Precision@K")

plt.ylim(
    0,
    1,
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.25,
)

save_figure(
    fig,
    "Figure_3_Precision_at_K",
)


# ============================================================
# FIGURE 4 — F1@100
# ============================================================

horizontal_bar(
    column="F1_100",
    title="Algorithm Comparison: F1@100",
    xlabel="F1@100",
    filename="Figure_4_F1_at_100",
    xlim=(0, 0.005),
    decimals=4,
)


# ============================================================
# FIGURE 5 — LIFT
# ============================================================

horizontal_bar(
    column="Lift",
    title="Algorithm Comparison: Lift over Random",
    xlabel="Lift",
    filename="Figure_5_Lift",
    xlim=(0, 6),
    decimals=1,
)


# ============================================================
# FIGURE 6 — ALL IMPORTANT METRICS
# ============================================================

metrics = [
    "ROC_AUC",
    "Average_Precision",
    "Precision_1000",
]

labels = [
    "ROC-AUC",
    "Average Precision",
    "Precision@1000",
]

fig = plt.figure(
    figsize=(11, 6)
)

x = np.arange(
    len(DATA)
)

width = 0.25

for i, (metric, label) in enumerate(
    zip(metrics, labels)
):
    plt.bar(
        x + (i - 1) * width,
        DATA[metric],
        width,
        label=label,
    )

plt.xticks(
    x,
    DATA["Algorithm"],
    rotation=25,
    ha="right",
)

plt.ylabel("Score")
plt.xlabel("Algorithm")
plt.title(
    "Comparison of Key Performance Metrics"
)

plt.ylim(
    0,
    1,
)

plt.legend()
plt.grid(
    axis="y",
    alpha=0.25,
)

save_figure(
    fig,
    "Figure_6_Key_Metrics",
)


# ============================================================
# SAVE EXACT DATA TABLE
# ============================================================

csv_path = (
    OUT_DIR /
    "algorithm_comparison_metrics.csv"
)

DATA.to_csv(
    csv_path,
    index=False,
)

print()
print("=" * 60)
print("All figures generated successfully.")
print(f"Output directory: {OUT_DIR.resolve()}")
print(f"Metrics CSV: {csv_path.resolve()}")
print("=" * 60)