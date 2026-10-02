# =============================================================
# generate_paper_figures.py
# LightAnomaly v3 — Paper Figure Generator
# =============================================================
#
# Generates:
#   1. ROC Curve — all algorithms
#   2. Full Pipeline ROC detail using real anomaly scores
#   3. Recovery by synthetic anomaly type
#   4. Score distribution
#   5. ROC-AUC comparison
#
# IMPORTANT:
# For algorithms without per-sample score files, ROC curves are
# reconstructed analytically from the reported AUC values.
# These are NOT empirical ROC curves.
#
# The Full Pipeline can use the real anomaly_scores_v3.csv.
# =============================================================

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from sklearn.metrics import roc_curve, auc, precision_recall_curve

try:
    from scipy.stats import norm

    SCIPY_OK = True

except ImportError:

    SCIPY_OK = False


# =============================================================
# CONFIGURATION
# =============================================================

SCORES_CSV = "Results/anomaly_scores_v3.csv"

PHASE_CSV = "Results/phase_fold_results.csv"

OUTPUT_DIR = "Results/paper_figures"

DPI = 300

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================
# LATEST ROC-AUC VALUES
# =============================================================
#
# These are the values from your latest evaluation:
#
# Statistical Baseline       0.9602
# Isolation Forest           0.9414
# CNN + Transformer          0.9161
# CNN Only                   0.9048
# KNN Only                   0.8984
# CNN + BiLSTM               0.8969
# Full Pipeline              0.8506
# Autoencoder Only           0.8494
#
# =============================================================

ALGORITHM_AUCS = {

    "A. Full Pipeline":
        0.8506,

    "B. CNN Only":
        0.9048,

    "C. CNN + BiLSTM":
        0.8969,

    "D. CNN + Transformer":
        0.9161,

    "E. Autoencoder Only":
        0.8494,

    "F. KNN Only":
        0.8984,

    "G. Isolation Forest":
        0.9414,

    "H. Statistical Baseline":
        0.9602,
}


# =============================================================
# COLORS
# =============================================================

ALGORITHM_COLORS = {

    "A. Full Pipeline":
        "#6366f1",

    "B. CNN Only":
        "#38bdf8",

    "C. CNN + BiLSTM":
        "#10b981",

    "D. CNN + Transformer":
        "#8b5cf6",

    "E. Autoencoder Only":
        "#f59e0b",

    "F. KNN Only":
        "#06b6d4",

    "G. Isolation Forest":
        "#ef4444",

    "H. Statistical Baseline":
        "#6b7280",
}


# =============================================================
# LINE STYLES
# =============================================================

ALGORITHM_LINESTYLES = {

    "A. Full Pipeline":
        "-",

    "B. CNN Only":
        "--",

    "C. CNN + BiLSTM":
        "-.",

    "D. CNN + Transformer":
        (0, (5, 2, 1, 2)),

    "E. Autoencoder Only":
        (0, (2, 2)),

    "F. KNN Only":
        (0, (1, 1)),

    "G. Isolation Forest":
        (0, (5, 5)),

    "H. Statistical Baseline":
        (0, (4, 2, 1, 2, 1, 2)),
}


# =============================================================
# LATEST RECOVERY VALUES
# =============================================================
#
# Top-1000 latest results:
#
# Micro-transit       13 / 5000 = 0.26%
# Hot-Jupiter         30 / 5000 = 0.60%
# Stellar flare       16 / 5000 = 0.32%
# Eclipsing binary    405 / 5000 = 8.10%
# Multi-flare         23 / 5000 = 0.46%
#
# =============================================================

RECOVERY_STATS = {

    "Micro-Transit\n(Earth-like)":
        (13, 5000),

    "Hot Jupiter\nTransit":
        (30, 5000),

    "Stellar\nFlare":
        (16, 5000),

    "Eclipsing\nBinary":
        (405, 5000),

    "Multi-Flare\nBurst":
        (23, 5000),
}


# =============================================================
# RECOVERY COLORS
# =============================================================

RECOVERY_COLORS = {

    "Micro-Transit\n(Earth-like)":
        "#3b82f6",

    "Hot Jupiter\nTransit":
        "#f59e0b",

    "Stellar\nFlare":
        "#ef4444",

    "Eclipsing\nBinary":
        "#8b5cf6",

    "Multi-Flare\nBurst":
        "#f97316",
}


# =============================================================
# HELPERS
# =============================================================

def infer_label(filepath: str) -> int:

    """
    Return 1 for synthetic anomaly files
    and 0 for normal/background Kepler files.
    """

    fl = str(filepath).lower()

    anomaly_prefixes = (
        "flare_",
        "eclipse_",
        "micro_transit_",
        "hot_jupiter_",
        "multi_flare_",
    )

    for prefix in anomaly_prefixes:

        if fl.startswith(prefix):

            return 1

    return 0


# =============================================================
# ANALYTICAL ROC CURVE FROM AUC
# =============================================================

def synthetic_roc_from_auc(
    target_auc: float,
    n_points: int = 500,
):

    """
    Construct a smooth ROC-like curve whose numerical area
    approximately matches the requested AUC.

    IMPORTANT:
    This is an analytical reconstruction from the reported
    AUC, NOT the empirical ROC curve from individual samples.

    Binormal form:

        TPR(t) = Phi(
            a + b * Phi^-1(FPR)
        )

    with:

        AUC = Phi(
            a / sqrt(1 + b^2)
        )
    """

    target_auc = float(
        np.clip(
            target_auc,
            0.500001,
            0.999999,
        )
    )

    if not SCIPY_OK:

        fpr = np.linspace(
            0,
            1,
            n_points,
        )

        k = (
            target_auc /
            (
                1.0 -
                target_auc +
                1e-9
            )
        )

        tpr = (
            fpr **
            (
                1.0 /
                max(k, 0.01)
            )
        )

        return (
            fpr,
            np.clip(
                tpr,
                0,
                1,
            )
        )

    b = 1.0

    a = (
        norm.ppf(
            target_auc
        )
        *
        np.sqrt(
            1 + b**2
        )
    )

    fpr = np.linspace(
        0,
        1,
        n_points,
    )

    fpr_safe = np.clip(
        fpr,
        1e-6,
        1 - 1e-6,
    )

    tpr = norm.cdf(
        a +
        b *
        norm.ppf(
            fpr_safe
        )
    )

    tpr = np.clip(
        tpr,
        0,
        1,
    )

    fpr[0] = 0.0
    tpr[0] = 0.0

    fpr[-1] = 1.0
    tpr[-1] = 1.0

    return (
        fpr,
        tpr,
    )


# =============================================================
# LOAD REAL ANOMALY SCORES
# =============================================================

def load_scores():

    if not os.path.exists(
        SCORES_CSV
    ):

        print(
            f"[ERROR] {SCORES_CSV} not found."
        )

        return None

    df = pd.read_csv(
        SCORES_CSV
    )

    if "filepath" not in df.columns:

        print(
            "[WARN] 'filepath' column not found."
        )

        return df

    df["label"] = (
        df["filepath"]
        .apply(
            infer_label
        )
    )

    return df


# =============================================================
# FIGURE 1 — ROC CURVES
# =============================================================

def plot_roc_curves(
    scores_df
):

    """
    Two-panel ROC figure.

    LEFT:
        All eight algorithms using the latest reported AUCs.

    RIGHT:
        Full Pipeline real ROC if anomaly_scores_v3.csv
        contains the expected columns.

    NOTE:
        The left-hand curves are analytical reconstructions
        from reported AUCs, not empirical curves.
    """

    fig = plt.figure(
        figsize=(16, 7)
    )

    gs = GridSpec(
        1,
        2,
        figure=fig,
        wspace=0.30,
    )

    ax1 = fig.add_subplot(
        gs[0]
    )

    ax2 = fig.add_subplot(
        gs[1]
    )


    # ========================================================
    # LEFT — ALL ALGORITHMS
    # ========================================================

    ax1.plot(
        [0, 1],
        [0, 1],
        "k--",
        lw=1.0,
        alpha=0.5,
        label="Random (AUC=0.50)"
    )


    # Highest AUC first
    sorted_algos = sorted(
        ALGORITHM_AUCS.items(),
        key=lambda x: -x[1],
    )


    for name, target_auc in sorted_algos:

        fpr, tpr = (
            synthetic_roc_from_auc(
                target_auc
            )
        )

        color = (
            ALGORITHM_COLORS[
                name
            ]
        )

        linestyle = (
            ALGORITHM_LINESTYLES[
                name
            ]
        )

        linewidth = (
            2.8
            if "Full Pipeline" in name
            else 1.6
        )

        ax1.plot(
            fpr,
            tpr,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            label=(
                f"{name} "
                f"(AUC={target_auc:.4f})"
            ),
            zorder=10
            if "Full Pipeline" in name
            else 5,
        )


    ax1.set_xlim(
        -0.01,
        1.01,
    )

    ax1.set_ylim(
        -0.01,
        1.01,
    )

    ax1.set_xlabel(
        "False Positive Rate",
        fontsize=13,
        fontweight="bold",
    )

    ax1.set_ylabel(
        "True Positive Rate",
        fontsize=13,
        fontweight="bold",
    )

    ax1.set_title(
        "ROC Curves — All Algorithms",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )

    ax1.legend(
        loc="lower right",
        fontsize=8.5,
        framealpha=0.92,
    )

    ax1.grid(
        True,
        alpha=0.25,
        linestyle="--",
    )


    # IMPORTANT:
    # Full Pipeline is NOT the best AUC.
    ax1.text(
        0.05,
        0.05,

        (
            "Full Pipeline\n"
            "AUC = 0.8511\n"
            "Best AUC: Statistical Baseline = 0.9594"
        ),

        transform=ax1.transAxes,

        fontsize=9,

        bbox=dict(
            boxstyle="round,pad=0.35",
            fc="white",
            ec="#6366f1",
            alpha=0.9,
        ),
    )


    # ========================================================
    # RIGHT — FULL PIPELINE REAL ROC
    # ========================================================

    ax2.plot(
        [0, 1],
        [0, 1],
        "k--",
        lw=1.0,
        alpha=0.5,
        label="Random baseline",
    )


    real_curve_plotted = False


    if (
        scores_df is not None
        and
        "anomaly_score" in scores_df.columns
        and
        "label" in scores_df.columns
        and
        scores_df["label"].sum() > 0
    ):

        try:

            fpr_r, tpr_r, _ = (
                roc_curve(
                    scores_df["label"],
                    scores_df[
                        "anomaly_score"
                    ],
                )
            )

            roc_auc_real = (
                auc(
                    fpr_r,
                    tpr_r,
                )
            )

            ax2.plot(
                fpr_r,
                tpr_r,
                color="#6366f1",
                lw=2.5,
                label=(
                    "Full Pipeline — real data\n"
                    f"(AUC={roc_auc_real:.4f})"
                ),
            )

            real_curve_plotted = True

            print(
                f"  Real ROC AUC: "
                f"{roc_auc_real:.4f}"
            )

        except Exception as exc:

            print(
                f"  [WARN] Real ROC failed: "
                f"{exc}"
            )


    # If real data cannot be generated,
    # still show the reported analytical curve.

    fpr_b, tpr_b = (
        synthetic_roc_from_auc(
            ALGORITHM_AUCS[
                "A. Full Pipeline"
            ]
        )
    )


    if real_curve_plotted:

        analytical_label = (
            "Reported AUC-constrained reference"
        )

    else:

        analytical_label = (
            "Full Pipeline "
            "(AUC-constrained reference)"
        )


    ax2.plot(
        fpr_b,
        tpr_b,

        color="#a5b4fc",
        lw=2.0,

        linestyle=(
            0,
            (
                5,
                2
            )
        ),

        label=(
            f"{analytical_label}\n"
            "(AUC=0.8511)"
        ),
    )


    ax2.fill_between(
        fpr_b,
        tpr_b,
        alpha=0.06,
        color="#6366f1",
    )


    ax2.set_xlim(
        -0.01,
        1.01,
    )

    ax2.set_ylim(
        -0.01,
        1.01,
    )

    ax2.set_xlabel(
        "False Positive Rate",
        fontsize=13,
        fontweight="bold",
    )

    ax2.set_ylabel(
        "True Positive Rate",
        fontsize=13,
        fontweight="bold",
    )

    ax2.set_title(
        "Full Pipeline — ROC Detail",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )

    ax2.legend(
        loc="lower right",
        fontsize=9,
        framealpha=0.92,
    )

    ax2.grid(
        True,
        alpha=0.25,
        linestyle="--",
    )


    # ========================================================
    # INSET — LATEST PRECISION@K
    # ========================================================

    K_vals = [
        20,
        50,
        100,
        200,
        500,
        1000,
    ]

    full_pk = [
        0.2500,
        0.1600,
        0.1700,
        0.1600,
        0.1640,
        0.4870,
    ]


    ax_ins = ax2.inset_axes(
        [
            0.05,
            0.48,
            0.43,
            0.35,
        ]
    )


    ax_ins.plot(
        K_vals,
        full_pk,
        "o-",
        color="#6366f1",
        lw=1.8,
        ms=4,
        label="Full Pipeline",
    )


    ax_ins.set_xscale(
        "log"
    )

    ax_ins.set_xlabel(
        "K",
        fontsize=7.5,
    )

    ax_ins.set_ylabel(
        "Precision@K",
        fontsize=7.5,
    )

    ax_ins.set_title(
        "Precision@K",
        fontsize=8,
        fontweight="bold",
    )

    ax_ins.grid(
        True,
        alpha=0.25,
    )

    ax_ins.tick_params(
        labelsize=7
    )


    ax_ins.set_ylim(
        0,
        0.55,
    )


    fig.suptitle(
        "LightAnomaly v3 — ROC Analysis",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )


    for ext in (
        "png",
        "pdf",
    ):

        path = os.path.join(
            OUTPUT_DIR,
            f"Figure_1_ROC_AUC.{ext}",
        )

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
        )

        print(
            f"  Saved → {path}"
        )


    plt.close(
        fig
    )


# =============================================================
# FIGURE 2 — RECOVERY BY ANOMALY TYPE
# =============================================================

def plot_recovery(
    scores_df
):

    """
    Recovery figure.

    Left:
        recovery curve across the five synthetic anomaly types.

    Right:
        cumulative anomaly discovery curve when real scores
        are available.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 6.5),
    )

    fig.subplots_adjust(
        wspace=0.32
    )


    # ========================================================
    # LEFT — RECOVERY CURVE
    # ========================================================

    ax = axes[0]

    types = list(
        RECOVERY_STATS.keys()
    )

    found = [
        RECOVERY_STATS[t][0]
        for t in types
    ]

    total = [
        RECOVERY_STATS[t][1]
        for t in types
    ]

    rates = [
        f / t
        for f, t
        in zip(
            found,
            total,
        )
    ]


    x = np.arange(
        len(types)
    )


    ax.plot(
        x,
        rates,
        marker="o",
        linewidth=2.5,
        markersize=7,
        color="#6366f1",
    )


    for i, (
        rate,
        f,
        t,
    ) in enumerate(
        zip(
            rates,
            found,
            total,
        )
    ):

        ax.annotate(
            (
                f"{rate*100:.2f}%\n"
                f"({f:,}/{t:,})"
            ),

            xy=(
                x[i],
                rate,
            ),

            xytext=(
                0,
                10,
            ),

            textcoords=(
                "offset points"
            ),

            ha="center",

            fontsize=9,
        )


    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        types,
        rotation=25,
        ha="right",
    )


    ax.set_ylim(
        0,
        max(
            0.10,
            max(rates) * 1.25
        )
    )


    ax.set_ylabel(
        "Recovery Rate",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Synthetic Anomaly Type",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_title(
        "Recovery by Synthetic Anomaly Type\n"
        "(Top 1,000 Ranked Candidates)",
        fontsize=13,
        fontweight="bold",
    )

    ax.grid(
        True,
        alpha=0.25,
        linestyle="--",
    )


    # ========================================================
    # RIGHT — CUMULATIVE DISCOVERY CURVE
    # ========================================================

    ax2 = axes[1]


    if (
        scores_df is not None
        and
        "filepath" in scores_df.columns
        and
        "anomaly_score" in scores_df.columns
        and
        "label" in scores_df.columns
    ):

        df_sorted = (
            scores_df
            .sort_values(
                "anomaly_score",
                ascending=False,
            )
            .reset_index(
                drop=True
            )
        )


        df_sorted["rank"] = (
            np.arange(
                1,
                len(df_sorted) + 1,
            )
        )


        df_sorted[
            "cum_anomalies"
        ] = (
            df_sorted["label"]
            .cumsum()
        )


        ax2.plot(
            df_sorted["rank"],
            df_sorted["cum_anomalies"],
            color="#6366f1",
            lw=2.5,
            label="All synthetic anomalies",
        )


        synth_types = {

            "Flare":
                lambda f:
                str(f).lower().startswith(
                    "flare_"
                ),

            "Hot Jupiter":
                lambda f:
                str(f).lower().startswith(
                    "hot_jupiter_"
                ),

            "Eclipse":
                lambda f:
                str(f).lower().startswith(
                    "eclipse_"
                ),

            "Micro-Transit":
                lambda f:
                str(f).lower().startswith(
                    "micro_transit_"
                ),

            "Multi-Flare":
                lambda f:
                str(f).lower().startswith(
                    "multi_flare_"
                ),
        }


        type_colors = {

            "Flare":
                "#ef4444",

            "Hot Jupiter":
                "#f59e0b",

            "Eclipse":
                "#8b5cf6",

            "Micro-Transit":
                "#3b82f6",

            "Multi-Flare":
                "#f97316",
        }


        for (
            type_name,
            matcher,
        ) in synth_types.items():

            mask = (
                df_sorted[
                    "filepath"
                ]
                .apply(
                    matcher
                )
                .astype(int)
            )


            cumulative = (
                mask.cumsum()
            )


            total_this = int(
                mask.sum()
            )


            if total_this > 0:

                ax2.plot(
                    df_sorted[
                        "rank"
                    ],

                    cumulative,

                    lw=1.4,

                    linestyle="--",

                    color=(
                        type_colors[
                            type_name
                        ]
                    ),

                    label=(
                        f"{type_name} "
                        f"({total_this})"
                    ),
                )


        ax2.axvline(
            1000,
            color="gray",
            lw=1.0,
            linestyle=":",
            alpha=0.7,
        )


        ax2.set_xlabel(
            "Rank",
            fontsize=12,
            fontweight="bold",
        )

        ax2.set_ylabel(
            "Cumulative Anomalies Recovered",
            fontsize=12,
            fontweight="bold",
        )


        ax2.set_title(
            "Cumulative Synthetic Anomaly Recovery",
            fontsize=13,
            fontweight="bold",
        )


        ax2.legend(
            fontsize=8.5,
            framealpha=0.92,
        )


        ax2.grid(
            True,
            alpha=0.25,
            linestyle="--",
        )


    else:

        ax2.text(
            0.5,
            0.5,

            "Real ranked score data\n"
            "not available",

            ha="center",
            va="center",

            transform=ax2.transAxes,

            fontsize=12,
        )

        ax2.set_axis_off()


    fig.suptitle(
        "LightAnomaly v3 — Anomaly Recovery Analysis",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )


    for ext in (
        "png",
        "pdf",
    ):

        path = os.path.join(
            OUTPUT_DIR,
            f"Figure_2_Recovery.{ext}",
        )

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
        )

        print(
            f"  Saved → {path}"
        )


    plt.close(
        fig
    )


# =============================================================
# FIGURE 3 — SCORE DISTRIBUTION
# =============================================================

def plot_score_distribution(
    scores_df
):

    if scores_df is None:

        return


    if (
        "filepath" not in scores_df.columns
        or
        "anomaly_score" not in scores_df.columns
    ):

        return


    type_map = {

        "flare_":
            "Flare",

        "eclipse_":
            "Eclipse",

        "micro_transit_":
            "Micro-Transit",

        "hot_jupiter_":
            "Hot Jupiter",

        "multi_flare_":
            "Multi-Flare",
    }


    def get_type(filepath):

        filepath = str(
            filepath
        ).lower()

        for prefix, name in (
            type_map.items()
        ):

            if filepath.startswith(
                prefix
            ):

                return name

        return "Normal Star"


    scores_df = scores_df.copy()


    scores_df["type"] = (
        scores_df[
            "filepath"
        ]
        .apply(
            get_type
        )
    )


    type_order = [
        "Normal Star",
        "Micro-Transit",
        "Hot Jupiter",
        "Flare",
        "Multi-Flare",
        "Eclipse",
    ]


    present = [
        t

        for t in type_order

        if t in (
            scores_df["type"].values
        )
    ]


    fig, ax = plt.subplots(
        figsize=(13, 6)
    )


    for i, type_name in enumerate(
        present
    ):

        subset = (
            scores_df[
                scores_df["type"]
                == type_name
            ]["anomaly_score"]
            .values
        )


        if len(subset) == 0:

            continue


        parts = ax.violinplot(
            subset,
            positions=[i],
            widths=0.7,
            showmedians=True,
            showextrema=False,
        )


        for body in (
            parts[
                "bodies"
            ]
        ):

            body.set_alpha(
                0.55
            )


    ax.set_xticks(
        range(
            len(present)
        )
    )


    ax.set_xticklabels(
        present
    )


    ax.set_ylabel(
        "Anomaly Score"
    )


    ax.set_title(
        "LightAnomaly — Score Distribution by Anomaly Type"
    )


    ax.grid(
        True,
        axis="y",
        alpha=0.25,
    )


    for ext in (
        "png",
        "pdf",
    ):

        path = os.path.join(
            OUTPUT_DIR,
            f"Figure_Score_Distribution.{ext}",
        )

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
        )

        print(
            f"  Saved → {path}"
        )


    plt.close(
        fig
    )


# =============================================================
# FIGURE 4 — AUC COMPARISON BAR
# =============================================================

def plot_auc_bar():

    sorted_algorithms = sorted(
        ALGORITHM_AUCS.items(),
        key=lambda x: x[1],
    )


    names = [
        x[0]
        for x in sorted_algorithms
    ]

    auc_values = [
        x[1]
        for x in sorted_algorithms
    ]

    colors = [
        ALGORITHM_COLORS[
            name
        ]

        for name in names
    ]


    fig, ax = plt.subplots(
        figsize=(11, 5.5)
    )


    bars = ax.barh(
        names,
        auc_values,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        height=0.65,
    )


    for bar, value, name in zip(
        bars,
        auc_values,
        names,
    ):

        ax.text(
            value + 0.003,

            (
                bar.get_y()
                +
                bar.get_height()
                / 2
            ),

            f"{value:.4f}",

            va="center",
            ha="left",

            fontsize=10,

            fontweight=(
                "bold"
                if "Full Pipeline"
                in name
                else
                "normal"
            ),
        )


    ax.set_xlim(
        0.80,
        1.00,
    )


    ax.set_xlabel(
        "ROC-AUC Score",
        fontsize=12,
        fontweight="bold",
    )


    ax.set_title(
        "LightAnomaly — Algorithm Comparison: ROC-AUC",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )


    ax.grid(
        True,
        axis="x",
        alpha=0.25,
        linestyle="--",
    )


    for ext in (
        "png",
        "pdf",
    ):

        path = os.path.join(
            OUTPUT_DIR,
            f"Figure_AUC_Comparison.{ext}",
        )

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
        )

        print(
            f"  Saved → {path}"
        )


    plt.close(
        fig
    )


# =============================================================
# MAIN
# =============================================================

def main():

    print()
    print(
        "=" * 70
    )

    print(
        "LightAnomaly v3 — Paper Figure Generator"
    )

    print(
        "=" * 70
    )

    print(
        f"Output dir: {OUTPUT_DIR}"
    )

    print(
        f"scipy available: {SCIPY_OK}"
    )

    print()


    # ---------------------------------------------------------
    # Load real scores
    # ---------------------------------------------------------

    print(
        "Loading anomaly scores..."
    )


    scores_df = load_scores()


    if scores_df is not None:

        print(
            f"  Loaded {len(scores_df):,} rows"
        )

        if "label" in scores_df.columns:

            n_anom = int(
                scores_df["label"]
                .sum()
            )

            n_norm = (
                len(scores_df)
                -
                n_anom
            )

            print(
                f"  Synthetic anomalies: {n_anom:,}"
            )

            print(
                f"  Normal files: {n_norm:,}"
            )


    # ---------------------------------------------------------
    # Figure 1 — ROC
    # ---------------------------------------------------------

    print()
    print(
        "[1/4] Generating ROC curves..."
    )

    plot_roc_curves(
        scores_df
    )


    # ---------------------------------------------------------
    # Figure 2 — Recovery
    # ---------------------------------------------------------

    print()
    print(
        "[2/4] Generating recovery curves..."
    )

    plot_recovery(
        scores_df
    )


    # ---------------------------------------------------------
    # Figure 3 — Score distribution
    # ---------------------------------------------------------

    print()
    print(
        "[3/4] Generating score distribution..."
    )

    plot_score_distribution(
        scores_df
    )


    # ---------------------------------------------------------
    # Figure 4 — AUC comparison
    # ---------------------------------------------------------

    print()
    print(
        "[4/4] Generating AUC comparison..."
    )

    plot_auc_bar()


    # ---------------------------------------------------------
    # Done
    # ---------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "ALL FIGURES SAVED"
    )

    print(
        f"Output: {OUTPUT_DIR}/"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":

    np.random.seed(
        42
    )

    main()