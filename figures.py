#!/usr/bin/env python3
"""
LightAnomaly v3 - Final Publication Figure Generator

This version is adapted to the ACTUAL phase_fold_results.csv schema:

    filepath
    rank
    anomaly_score
    best_period_days
    transit_score
    is_planet_candidate
    error

It does NOT expect periodogram-power or phase/folded-flux columns.

It will:

1. Generate Figure 7:
       UMAP latent embedding space

2. Generate Figure 8:
       A TRUE Lomb-Scargle periodogram when the raw candidate
       light curve can be found and loaded.

       If the raw candidate cannot be loaded, it creates a
       clearly-labelled "candidate period-search summary"
       instead of pretending it is a Lomb-Scargle periodogram.

3. Generate Figure 9:
       A true phase-folded light curve when the raw candidate
       light curve can be found.

4. Generate Figure 10:
       High-scoring candidate / error analysis.

5. Generate synthetic anomaly recovery figure from the
    host-free evaluation population.

6. Generate score-distribution figure.

No retraining is required.

Run from:
    E:\\LightAnomalyV2

Usage:
    python figures.py

Optional:
    Set CANDIDATE_FILE below if you know the exact raw file.
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Optional dependencies
# ------------------------------------------------------------

try:
    import umap.umap_ as umap
    UMAP_AVAILABLE = True
except Exception:
    UMAP_AVAILABLE = False

try:
    from astropy.timeseries import LombScargle
    ASTROPY_AVAILABLE = True
except Exception:
    ASTROPY_AVAILABLE = False

try:
    from astropy.io import fits
    ASTROPY_FITS_AVAILABLE = True
except Exception:
    ASTROPY_FITS_AVAILABLE = False


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path.cwd()
RESULTS_DIR = PROJECT_ROOT / "Results"
OUTPUT_DIR = RESULTS_DIR / "paper_figures"

EMBEDDINGS_FILE = RESULTS_DIR / "all_embeddings_v3.npy"
FILEPATHS_FILE = RESULTS_DIR / "all_filepaths_v3.npy"
SCORES_FILE = RESULTS_DIR / "anomaly_scores_v3.csv"
PHASE_FOLD_FILE = RESULTS_DIR / "phase_fold_results.csv"
CLASSIFIED_FILE = RESULTS_DIR / "classified_anomalies.csv"
PLANET_DIR = PROJECT_ROOT / "Datasets" / "Real_Planets"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# OPTIONAL MANUAL CANDIDATE
# ============================================================
#
# Example:
# CANDIDATE_FILE = Path(
#     r"E:\LightAnomalyV2\somewhere\kplr011146592-2009166043257_llc.npy"
# )
#
# Use this exact light curve for Lomb-Scargle and phase-folding figures.
#
CANDIDATE_FILE = PROJECT_ROOT / "Datasets" / "Kepler_Processed" / (
    "kplr011146592-2009166043257_llc.npy"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

MAX_UMAP_POINTS = 60000

UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.15
UMAP_METRIC = "cosine"

# Number of top ranked candidates to inspect for a raw file.
RAW_CANDIDATE_SEARCH_LIMIT = 100

# Minimum points required for LS/phase-fold plots.
MIN_LIGHT_CURVE_POINTS = 30


# ============================================================
# LATEST SYNTHETIC RECOVERY RESULTS
# ============================================================

RECOVERY_DATA = {
    "Micro-transit": (13, 5000),
    "Hot-Jupiter transit": (30, 5000),
    "Stellar flare": (16, 5000),
    "Eclipsing binary": (405, 5000),
    "Multi-flare burst": (23, 5000),
}


# ============================================================
# HELPERS
# ============================================================

def print_header(title: str):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def save_figure(
    fig,
    stem: str,
):
    png = OUTPUT_DIR / f"{stem}.png"
    pdf = OUTPUT_DIR / f"{stem}.pdf"

    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[+] Saved: {png}")
    print(f"[+] Saved: {pdf}")


def normalize_column_name(name: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower(),
    ).strip("_")


def find_column(
    df: pd.DataFrame,
    candidates: list[str],
):
    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    for candidate in candidates:
        key = normalize_column_name(candidate)

        if key in normalized:
            return normalized[key]

    for candidate in candidates:
        key = normalize_column_name(candidate)

        for norm_col, original_col in normalized.items():

            if key in norm_col:
                return original_col

    return None


def load_npy(
    path: Path,
):
    if not path.exists():
        return None

    return np.load(
        path,
        allow_pickle=True,
    )


# ============================================================
# LOAD EXISTING PROJECT DATA
# ============================================================

def load_project_data():
    print_header(
        "Loading existing LightAnomaly outputs"
    )

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Missing:\n{EMBEDDINGS_FILE}"
        )

    embeddings = np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False,
    )

    print(
        f"[+] Embeddings shape: "
        f"{embeddings.shape}"
    )

    filepaths = load_npy(
        FILEPATHS_FILE
    )

    if filepaths is not None:
        filepaths = np.asarray(
            filepaths
        ).reshape(-1)

        print(
            f"[+] File paths: "
            f"{len(filepaths):,}"
        )

    else:
        print(
            "[!] all_filepaths_v3.npy not found."
        )

    if not SCORES_FILE.exists():
        raise FileNotFoundError(
            f"Missing:\n{SCORES_FILE}"
        )

    scores_df = pd.read_csv(
        SCORES_FILE
    )

    planet_basenames = {
        path.name
        for path in PLANET_DIR.glob("*.npy")
    } if PLANET_DIR.exists() else set()

    if planet_basenames and filepaths is not None:
        keep = np.array([
            Path(str(filepath)).name not in planet_basenames
            for filepath in filepaths
        ], dtype=bool)

        if not keep.all():
            print(
                f"[+] Excluding {int((~keep).sum()):,} "
                "confirmed planet-host rows."
            )
            embeddings = embeddings[keep]
            filepaths = filepaths[keep]
            scores_df = scores_df.iloc[
                np.flatnonzero(keep)
            ].reset_index(drop=True)

    print(
        f"[+] anomaly_scores_v3.csv rows: "
        f"{len(scores_df):,}"
    )

    print(
        "[+] anomaly_scores_v3.csv columns:"
    )

    for col in scores_df.columns:
        print(
            f"    {col}"
        )

    if PHASE_FOLD_FILE.exists():

        phase_df = pd.read_csv(
            PHASE_FOLD_FILE
        )

        if planet_basenames and "filepath" in phase_df.columns:
            phase_df = phase_df[
                ~phase_df["filepath"].map(
                    lambda filepath: Path(str(filepath)).name
                    in planet_basenames
                )
            ].reset_index(drop=True)

        print(
            f"[+] phase_fold_results.csv rows: "
            f"{len(phase_df):,}"
        )

        print(
            "[+] phase_fold_results.csv columns:"
        )

        for col in phase_df.columns:
            print(
                f"    {col}"
            )

    else:

        phase_df = None

        print(
            "[!] phase_fold_results.csv not found."
        )

    return (
        embeddings,
        filepaths,
        scores_df,
        phase_df,
    )


# ============================================================
# SCORE COLUMN
# ============================================================

def get_score_column(
    df: pd.DataFrame,
):
    return find_column(
        df,
        [
            "anomaly_score",
            "combined_score",
            "final_score",
            "score",
            "normalized_score",
            "total_score",
            "rank_score",
        ],
    )


# ============================================================
# ALIGN EMBEDDINGS / FILEPATHS / SCORES
# ============================================================

def align_embedding_data(
    embeddings,
    filepaths,
    scores_df,
):
    score_col = get_score_column(
        scores_df
    )

    if score_col is None:
        raise RuntimeError(
            "Could not identify anomaly score column."
        )

    scores = pd.to_numeric(
        scores_df[score_col],
        errors="coerce",
    ).to_numpy()

    n = min(
        len(embeddings),
        len(scores),
    )

    if filepaths is not None:
        n = min(
            n,
            len(filepaths),
        )

    if (
        len(embeddings) != len(scores)
        or
        (
            filepaths is not None
            and
            len(filepaths) != len(embeddings)
        )
    ):
        print(
            "[WARN] File lengths differ:"
        )

        print(
            f"       embeddings = {len(embeddings):,}"
        )

        print(
            f"       scores     = {len(scores):,}"
        )

        if filepaths is not None:
            print(
                f"       filepaths  = {len(filepaths):,}"
            )

        print(
            f"[WARN] Using first {n:,} aligned rows."
        )

    embeddings = embeddings[:n]
    scores = scores[:n]

    if filepaths is not None:
        filepaths = np.asarray(
            filepaths
        ).reshape(-1)[:n]

    valid = np.isfinite(
        embeddings
    ).all(axis=1)

    valid &= np.isfinite(
        scores
    )

    embeddings = embeddings[valid]
    scores = scores[valid]

    if filepaths is not None:
        filepaths = filepaths[valid]

    print(
        f"[+] Valid aligned rows: "
        f"{len(embeddings):,}"
    )

    print(
        f"[+] Score column: {score_col}"
    )

    return (
        embeddings,
        filepaths,
        scores,
    )


# ============================================================
# FILEPATH -> DATA TYPE
# ============================================================

def infer_synthetic_type(
    filepath,
):
    if filepath is None:
        return "Normal"

    text = str(
        filepath
    ).lower()

    patterns = [
        (
            "micro_transit_",
            "Micro-transit",
        ),
        (
            "micro-transit_",
            "Micro-transit",
        ),
        (
            "hot_jupiter_",
            "Hot-Jupiter transit",
        ),
        (
            "hot-jupiter_",
            "Hot-Jupiter transit",
        ),
        (
            "multi_flare_",
            "Multi-flare burst",
        ),
        (
            "multi-flare_",
            "Multi-flare burst",
        ),
        (
            "eclipse_",
            "Eclipsing binary",
        ),
        (
            "flare_",
            "Stellar flare",
        ),
    ]

    for prefix, label in patterns:

        if text.startswith(prefix):
            return label

        if (
            f"/{prefix}" in text
            or
            f"\\{prefix}" in text
        ):
            return label

    return "Normal"


# ============================================================
# FIGURE 7 — UMAP
# ============================================================

def figure_7_umap(
    embeddings,
    filepaths,
    scores,
):
    print_header(
        "Figure 7 — UMAP latent embedding"
    )

    if not UMAP_AVAILABLE:
        raise ImportError(
            "Install UMAP with:\n"
            "pip install umap-learn"
        )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    total = len(
        embeddings
    )

    if total > MAX_UMAP_POINTS:

        indices = rng.choice(
            total,
            size=MAX_UMAP_POINTS,
            replace=False,
        )

        plot_embeddings = embeddings[
            indices
        ]

        plot_scores = scores[
            indices
        ]

        plot_filepaths = (
            filepaths[indices]
            if filepaths is not None
            else None
        )

        print(
            f"[+] Using {MAX_UMAP_POINTS:,} "
            f"of {total:,} points."
        )

    else:

        plot_embeddings = embeddings
        plot_scores = scores
        plot_filepaths = filepaths

    # --------------------------------------------------------
    # UMAP cache
    # --------------------------------------------------------

    cache_file = (
        RESULTS_DIR /
        "umap_cache_v3.npy"
    )

    coords = None

    if cache_file.exists():

        try:

            cached = np.load(
                cache_file,
                allow_pickle=False,
            )

            if (
                cached.ndim == 2
                and
                cached.shape[1] == 2
                and
                cached.shape[0] == len(
                    plot_embeddings
                )
            ):

                coords = cached

                print(
                    "[+] Using compatible UMAP cache."
                )

        except Exception as exc:

            print(
                f"[WARN] UMAP cache rejected: "
                f"{exc}"
            )

    # --------------------------------------------------------
    # Compute UMAP if needed
    # --------------------------------------------------------

    if coords is None:

        print(
            "[+] Computing UMAP..."
        )

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_SEED,
            transform_seed=RANDOM_SEED,
            verbose=True,
        )

        coords = reducer.fit_transform(
            plot_embeddings
        )

        try:

            np.save(
                cache_file,
                coords,
            )

            print(
                f"[+] Saved UMAP cache: "
                f"{cache_file}"
            )

        except Exception as exc:

            print(
                f"[WARN] Could not save UMAP cache: "
                f"{exc}"
            )

    # --------------------------------------------------------
    # Score-coloured UMAP
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(11, 8)
    )

    scatter = plt.scatter(
        coords[:, 0],
        coords[:, 1],
        c=plot_scores,
        cmap="plasma",
        s=3,
        alpha=0.45,
        linewidths=0,
    )

    cbar = plt.colorbar(
        scatter,
        pad=0.02,
    )

    cbar.set_label(
        "Anomaly Score"
    )

    plt.xlabel(
        "UMAP Dimension 1"
    )

    plt.ylabel(
        "UMAP Dimension 2"
    )

    plt.title(
        "LightAnomaly v3 — UMAP Latent Embedding Space",
        fontsize=14,
        fontweight="bold",
    )

    plt.grid(
        alpha=0.12
    )

    plt.tight_layout()

    save_figure(
        fig,
        "Figure_7_UMAP_Embedding_Space"
    )

    # --------------------------------------------------------
    # Type-coloured UMAP
    # --------------------------------------------------------

    if plot_filepaths is not None:

        types = np.array([
            infer_synthetic_type(
                x
            )
            for x in plot_filepaths
        ])

        order = [
            "Normal",
            "Micro-transit",
            "Hot-Jupiter transit",
            "Stellar flare",
            "Eclipsing binary",
            "Multi-flare burst",
        ]

        fig = plt.figure(
            figsize=(11, 8)
        )

        for data_type in order:

            mask = (
                types == data_type
            )

            if not np.any(mask):
                continue

            plt.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=3,
                alpha=0.4,
                label=data_type,
            )

        plt.xlabel(
            "UMAP Dimension 1"
        )

        plt.ylabel(
            "UMAP Dimension 2"
        )

        plt.title(
            "LightAnomaly v3 — UMAP by Data Type",
            fontsize=14,
            fontweight="bold",
        )

        plt.legend(
            fontsize=8,
            markerscale=3,
        )

        plt.grid(
            alpha=0.12
        )

        plt.tight_layout()

        save_figure(
            fig,
            "Figure_7b_UMAP_By_Data_Type"
        )


# ============================================================
# FIND RAW CANDIDATE FILE
# ============================================================

def locate_candidate_file(
    phase_df: pd.DataFrame,
):
    """
    Search for a real raw file named in phase_fold_results.csv.

    Search strategy:
        1. Manual CANDIDATE_FILE
        2. Search project directory recursively
        3. Search Results/
        4. Search parent project directory
    """

    if CANDIDATE_FILE is not None:

        candidate = Path(
            CANDIDATE_FILE
        )

        if candidate.exists():

            print(
                f"[+] Using manual candidate: "
                f"{candidate}"
            )

            return candidate

        print(
            f"[WARN] Manual candidate does not exist: "
            f"{candidate}"
        )

    if (
        phase_df is None
        or
        "filepath" not in phase_df.columns
    ):
        return None

    # Prefer a candidate marked true.
    candidate_rows = phase_df.copy()

    if "is_planet_candidate" in candidate_rows.columns:

        true_mask = (
            candidate_rows[
                "is_planet_candidate"
            ]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        )

        if true_mask.any():

            candidate_rows = (
                candidate_rows[
                    true_mask
                ]
                .sort_values(
                    "transit_score"
                    if
                    "transit_score"
                    in candidate_rows.columns
                    else "rank"
                )
            )

    elif "transit_score" in candidate_rows.columns:

        candidate_rows = (
            candidate_rows
            .sort_values(
                "transit_score",
                ascending=False,
            )
        )

    elif "rank" in candidate_rows.columns:

        candidate_rows = (
            candidate_rows
            .sort_values(
                "rank"
            )
        )

    candidate_rows = candidate_rows.head(
        RAW_CANDIDATE_SEARCH_LIMIT
    )

    # Search each referenced basename.
    search_roots = [
        PROJECT_ROOT,
        RESULTS_DIR,
    ]

    for root in search_roots:

        if not root.exists():
            continue

        for _, row in candidate_rows.iterrows():

            requested = str(
                row["filepath"]
            ).strip()

            if not requested:
                continue

            requested_path = Path(
                requested
            )

            # If CSV contains a relative path.
            direct = (
                root /
                requested_path
            )

            if direct.exists():
                print(
                    f"[+] Found candidate: "
                    f"{direct}"
                )
                return direct

            # Search by basename.
            basename = requested_path.name

            try:

                matches = list(
                    root.rglob(
                        basename
                    )
                )

            except Exception:
                matches = []

            if matches:

                print(
                    f"[+] Found candidate: "
                    f"{matches[0]}"
                )

                return matches[0]

    print(
        "[!] Could not locate any referenced raw "
        "candidate light curve."
    )

    return None


# ============================================================
# LOAD RAW LIGHT CURVE
# ============================================================

def load_raw_light_curve(
    path: Path,
):
    """
    Load common CSV / NPY / FITS light-curve formats.

    NPY support:
        - Nx2 array: [time, flux]
        - 2xN array: [time, flux]
        - structured array with time/flux fields
        - dict/object containing time/flux-like arrays
        - 1D array: treated as flux only; synthetic index time is used

    A synthetic index is acceptable for visualization but should not
    be described as physical observation time in the paper.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Candidate file not found:\n{path}"
        )

    suffix = path.suffix.lower()

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    if suffix == ".csv":

        df = pd.read_csv(
            path
        )

        time_col = find_column(
            df,
            [
                "time",
                "t",
                "time_days",
                "bjd",
                "btjd",
            ],
        )

        flux_col = find_column(
            df,
            [
                "flux",
                "pdcsap_flux",
                "sap_flux",
                "normalized_flux",
            ],
        )

        if (
            time_col is None
            or
            flux_col is None
        ):
            raise ValueError(
                f"Could not identify time/flux "
                f"columns in {path}"
            )

        return (
            pd.to_numeric(
                df[time_col],
                errors="coerce",
            ).to_numpy(),
            pd.to_numeric(
                df[flux_col],
                errors="coerce",
            ).to_numpy(),
        )

    # --------------------------------------------------------
    # NPY
    # --------------------------------------------------------

    if suffix == ".npy":

        obj = np.load(
            path,
            allow_pickle=True,
        )

        # Object array / dict
        if isinstance(
            obj,
            np.ndarray,
        ) and obj.dtype == object:

            try:
                obj_value = obj.item()
            except Exception:
                obj_value = None

            if isinstance(
                obj_value,
                dict,
            ):

                time = None
                flux = None

                for key in [
                    "time",
                    "times",
                    "TIME",
                    "Time",
                    "t",
                ]:
                    if key in obj_value:
                        time = np.asarray(
                            obj_value[key],
                            dtype=float,
                        )
                        break

                for key in [
                    "flux",
                    "FLUX",
                    "Flux",
                    "pdcsap_flux",
                    "normalized_flux",
                ]:
                    if key in obj_value:
                        flux = np.asarray(
                            obj_value[key],
                            dtype=float,
                        )
                        break

                if (
                    time is not None
                    and
                    flux is not None
                ):
                    return (
                        time,
                        flux,
                    )

        arr = np.asarray(
            obj
        )

        # Structured array
        if arr.dtype.names is not None:

            time_name = None
            flux_name = None

            for key in [
                "time",
                "TIME",
                "Time",
                "t",
            ]:
                if key in arr.dtype.names:
                    time_name = key
                    break

            for key in [
                "flux",
                "FLUX",
                "Flux",
                "PDCSAP_FLUX",
                "SAP_FLUX",
            ]:
                if key in arr.dtype.names:
                    flux_name = key
                    break

            if (
                time_name is not None
                and
                flux_name is not None
            ):
                return (
                    np.asarray(
                        arr[time_name],
                        dtype=float,
                    ),
                    np.asarray(
                        arr[flux_name],
                        dtype=float,
                    ),
                )

        # Nx2
        if (
            arr.ndim == 2
            and
            arr.shape[1] == 2
        ):

            return (
                arr[:, 0].astype(float),
                arr[:, 1].astype(float),
            )

        # 2xN
        if (
            arr.ndim == 2
            and
            arr.shape[0] == 2
        ):

            return (
                arr[0].astype(float),
                arr[1].astype(float),
            )

        # 1D = flux only
        if arr.ndim == 1:

            flux = arr.astype(float)

            time = np.arange(
                len(flux),
                dtype=float,
            )

            print(
                "[WARN] Candidate NPY contains only one "
                "dimension. Using sample index as time."
            )

            return (
                time,
                flux,
            )

        raise ValueError(
            f"Unsupported NPY light-curve shape "
            f"{arr.shape} in {path}"
        )

    # --------------------------------------------------------
    # FITS
    # --------------------------------------------------------

    if suffix in {
        ".fits",
        ".fit",
    }:

        if not ASTROPY_FITS_AVAILABLE:
            raise ImportError(
                "astropy is required for FITS support."
            )

        with fits.open(
            path
        ) as hdul:

            table = hdul[1].data

            names = table.names

            time_name = None
            flux_name = None

            for key in [
                "TIME",
                "time",
            ]:
                if key in names:
                    time_name = key
                    break

            for key in [
                "PDCSAP_FLUX",
                "SAP_FLUX",
                "FLUX",
            ]:
                if key in names:
                    flux_name = key
                    break

            if (
                time_name is None
                or
                flux_name is None
            ):
                raise ValueError(
                    f"Could not identify TIME/FLUX in {path}"
                )

            return (
                np.asarray(
                    table[time_name],
                    dtype=float,
                ),
                np.asarray(
                    table[flux_name],
                    dtype=float,
                ),
            )

    raise ValueError(
        f"Unsupported candidate format: {path}"
    )


# ============================================================
# CLEAN LIGHT CURVE
# ============================================================

def clean_light_curve(
    time,
    flux,
):
    time = np.asarray(
        time,
        dtype=float,
    )

    flux = np.asarray(
        flux,
        dtype=float,
    )

    n = min(
        len(time),
        len(flux),
    )

    time = time[:n]
    flux = flux[:n]

    valid = (
        np.isfinite(time)
        &
        np.isfinite(flux)
    )

    time = time[valid]
    flux = flux[valid]

    if len(time) < MIN_LIGHT_CURVE_POINTS:
        raise ValueError(
            f"Only {len(time)} valid points available; "
            f"need at least {MIN_LIGHT_CURVE_POINTS}."
        )

    order = np.argsort(
        time
    )

    time = time[
        order
    ]

    flux = flux[
        order
    ]

    # Remove duplicate times.
    unique_time, unique_idx = np.unique(
        time,
        return_index=True,
    )

    flux = flux[
        unique_idx
    ]

    time = unique_time

    baseline = np.median(
        flux
    )

    if not np.isfinite(baseline) or baseline == 0:
        raise ValueError(
            "Invalid flux baseline."
        )

    flux = (
        flux - baseline
    ) / baseline

    return (
        time,
        flux,
    )


# ============================================================
# SELECT CANDIDATE ROW
# ============================================================

def select_candidate_row(
    phase_df: pd.DataFrame,
):
    if phase_df is None or len(phase_df) == 0:
        return None

    work = phase_df.copy()

    # Prefer candidates explicitly marked true.
    if "is_planet_candidate" in work.columns:

        flags = (
            work[
                "is_planet_candidate"
            ]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                    "yes",
                ]
            )
        )

        marked = work[
            flags
        ]

        if len(marked) > 0:

            if "transit_score" in marked.columns:
                marked = marked.sort_values(
                    "transit_score",
                    ascending=False,
                )

            return marked.iloc[0]

    # Otherwise highest transit score.
    if "transit_score" in work.columns:

        work["transit_score_num"] = pd.to_numeric(
            work["transit_score"],
            errors="coerce",
        )

        work = work.sort_values(
            "transit_score_num",
            ascending=False,
        )

        return work.iloc[0]

    # Otherwise best rank.
    if "rank" in work.columns:

        work["rank_num"] = pd.to_numeric(
            work["rank"],
            errors="coerce",
        )

        work = work.sort_values(
            "rank_num"
        )

        return work.iloc[0]

    return work.iloc[0]


# ============================================================
# FIGURE 8 — TRUE LOMB-SCARGLE PERIODICITY
# ============================================================

def figure_8_lomb_scargle(
    phase_df,
):
    print_header(
        "Figure 8 — Lomb–Scargle periodicity analysis"
    )

    if phase_df is None:
        print(
            "[!] No phase-fold results available."
        )
        return None

    row = select_candidate_row(
        phase_df
    )

    if row is None:
        print(
            "[!] No candidate row available."
        )
        return None

    filepath = str(
        row.get(
            "filepath",
            "",
        )
    )

    supplied_period = pd.to_numeric(
        row.get(
            "best_period_days",
            np.nan,
        ),
        errors="coerce",
    )

    transit_score = pd.to_numeric(
        row.get(
            "transit_score",
            np.nan,
        ),
        errors="coerce",
    )

    print(
        f"[+] Selected candidate: {filepath}"
    )

    print(
        f"[+] Existing best_period_days: "
        f"{supplied_period}"
    )

    print(
        f"[+] Existing transit_score: "
        f"{transit_score}"
    )

    candidate_path = locate_candidate_file(
        phase_df
    )

    if candidate_path is None:

        print(
            "[!] Raw candidate file could not be found."
        )

        print(
            "[!] Cannot create a true Lomb–Scargle "
            "periodogram without time + flux."
        )

        print(
            "[!] Figure 8 will NOT be fabricated."
        )

        return None

    if not ASTROPY_AVAILABLE:
        print(
            "[!] astropy is required:"
        )
        print(
            "    pip install astropy"
        )
        return None

    try:

        time, flux = load_raw_light_curve(
            candidate_path
        )

        time, flux = clean_light_curve(
            time,
            flux,
        )

    except Exception as exc:

        print(
            f"[!] Could not load candidate "
            f"{candidate_path}: {exc}"
        )

        return None

    duration = (
        time.max()
        -
        time.min()
    )

    if duration <= 0:
        print(
            "[!] Invalid time baseline."
        )
        return None

    dt = np.diff(
        time
    )

    dt = dt[
        np.isfinite(dt)
        &
        (dt > 0)
    ]

    cadence = (
        float(
            np.median(dt)
        )
        if len(dt)
        else duration / max(
            len(time) - 1,
            1,
        )
    )

    min_period = max(
        0.2,
        cadence * 5,
    )

    max_period = max(
        min_period * 2,
        duration / 2,
    )

    periods = np.linspace(
        min_period,
        max_period,
        20000,
    )

    frequencies = (
        1.0 /
        periods
    )

    print(
        f"[+] Points: {len(time):,}"
    )

    print(
        f"[+] Baseline: {duration:.3f}"
    )

    print(
        f"[+] Period search: "
        f"{min_period:.4f} - "
        f"{max_period:.4f} days"
    )

    power = (
        LombScargle(
            time,
            flux,
        )
        .power(
            frequencies
        )
    )

    best_idx = int(
        np.argmax(
            power
        )
    )

    best_period = float(
        periods[
            best_idx
        ]
    )

    print(
        f"[+] Lomb–Scargle best period: "
        f"{best_period:.6f} days"
    )

    fig = plt.figure(
        figsize=(11, 7)
    )

    # Raw light curve in upper panel
    ax1 = plt.subplot(
        2,
        1,
        1,
    )

    ax1.plot(
        time,
        flux,
        ".",
        markersize=2,
    )

    ax1.set_xlabel(
        "Time"
    )

    ax1.set_ylabel(
        "Normalized Flux"
    )

    ax1.set_title(
        f"Candidate Light Curve — {candidate_path.name}",
        fontsize=11,
        fontweight="bold",
    )

    ax1.grid(
        alpha=0.2
    )

    # LS panel
    ax2 = plt.subplot(
        2,
        1,
        2,
    )

    ax2.plot(
        periods,
        power,
        linewidth=1.3,
    )

    ax2.axvline(
        best_period,
        linestyle="--",
        linewidth=1.5,
    )

    ax2.annotate(
        f"Best P = {best_period:.5f} d",
        xy=(
            best_period,
            power[best_idx],
        ),
        xytext=(
            10,
            10,
        ),
        textcoords="offset points",
    )

    ax2.set_xlabel(
        "Period (days)"
    )

    ax2.set_ylabel(
        "Lomb–Scargle Power"
    )

    ax2.set_title(
        "Lomb–Scargle Periodogram",
        fontsize=11,
        fontweight="bold",
    )

    ax2.grid(
        alpha=0.2
    )

    plt.tight_layout()

    save_figure(
        fig,
        "Figure_8_Lomb_Scargle_Periodicity",
    )

    return {
        "candidate_path": candidate_path,
        "time": time,
        "flux": flux,
        "best_period": best_period,
        "supplied_period": supplied_period,
        "transit_score": transit_score,
    }


# ============================================================
# FIGURE 9 — TRUE PHASE FOLD
# ============================================================

def figure_9_phase_fold(
    ls_result,
):
    print_header(
        "Figure 9 — Phase-folded transit candidate"
    )

    if ls_result is None:
        print(
            "[!] No valid Lomb–Scargle candidate."
        )

        print(
            "[!] Figure 9 cannot be generated."
        )

        return

    time = ls_result["time"]
    flux = ls_result["flux"]
    period = ls_result["best_period"]
    candidate_path = ls_result["candidate_path"]

    if period <= 0:
        print(
            "[!] Invalid candidate period."
        )
        return

    t0 = time.min()

    phase = (
        (
            time - t0
        )
        /
        period
    ) % 1.0

    # Center on zero.
    phase = (
        phase + 0.5
    ) % 1.0 - 0.5

    order = np.argsort(
        phase
    )

    phase_sorted = phase[
        order
    ]

    flux_sorted = flux[
        order
    ]

    # --------------------------------------------------------
    # Running-bin median for a cleaner visual trend.
    # --------------------------------------------------------

    bins = np.linspace(
        -0.5,
        0.5,
        101,
    )

    centers = (
        bins[:-1]
        +
        bins[1:]
    ) / 2

    medians = []

    for left, right in zip(
        bins[:-1],
        bins[1:],
    ):

        mask = (
            (phase_sorted >= left)
            &
            (phase_sorted < right)
        )

        if mask.sum() >= 3:

            medians.append(
                np.median(
                    flux_sorted[
                        mask
                    ]
                )
            )

        else:

            medians.append(
                np.nan
            )

    medians = np.asarray(
        medians
    )

    fig = plt.figure(
        figsize=(10, 6)
    )

    plt.scatter(
        phase_sorted,
        flux_sorted,
        s=5,
        alpha=0.35,
        label="Observations",
    )

    plt.plot(
        centers,
        medians,
        linewidth=2.0,
        label="Binned median",
    )

    plt.axvline(
        0.0,
        linestyle="--",
        linewidth=1.0,
        alpha=0.6,
    )

    plt.xlabel(
        "Orbital Phase",
        fontsize=12,
    )

    plt.ylabel(
        "Normalized Flux",
        fontsize=12,
    )

    plt.title(
        f"Phase-Folded Transit Candidate\n"
        f"{candidate_path.name} "
        f"(P = {period:.5f} days)",
        fontsize=13,
        fontweight="bold",
    )

    plt.xlim(
        -0.5,
        0.5,
    )

    plt.grid(
        alpha=0.2,
    )

    plt.legend()

    plt.tight_layout()

    save_figure(
        fig,
        "Figure_9_Phase_Folded_Transit_Candidate",
    )


# ============================================================
# FIGURE 10 — ERROR ANALYSIS
# ============================================================

def figure_10_error_analysis(
    phase_df: pd.DataFrame,
    scores_df: pd.DataFrame,
):
    print_header(
        "Figure 10 — False-positive / error analysis"
    )

    if phase_df is None:
        print(
            "[!] No phase-fold result table."
        )
        return

    work = phase_df.copy()

    # Select top candidates by anomaly score.
    if "anomaly_score" in work.columns:

        work["anomaly_score_num"] = pd.to_numeric(
            work["anomaly_score"],
            errors="coerce",
        )

        work = work.sort_values(
            "anomaly_score_num",
            ascending=False,
        )

    elif "rank" in work.columns:

        work["rank_num"] = pd.to_numeric(
            work["rank"],
            errors="coerce",
        )

        work = work.sort_values(
            "rank_num"
        )

    top = work.head(6)

    if len(top) == 0:
        print(
            "[!] No candidates for error analysis."
        )
        return

    fig = plt.figure(
        figsize=(12, 8)
    )

    ncols = 2
    nrows = int(
        np.ceil(
            len(top) / ncols
        )
    )

    for i, (_, row) in enumerate(
        top.iterrows()
    ):

        ax = plt.subplot(
            nrows,
            ncols,
            i + 1,
        )

        filepath = str(
            row.get(
                "filepath",
                "Unknown",
            )
        )

        anomaly_score = row.get(
            "anomaly_score",
            np.nan,
        )

        period = row.get(
            "best_period_days",
            np.nan,
        )

        transit_score = row.get(
            "transit_score",
            np.nan,
        )

        is_candidate = row.get(
            "is_planet_candidate",
            False,
        )

        error = row.get(
            "error",
            "",
        )

        ax.axis("off")

        ax.text(
            0.05,
            0.88,
            f"Rank: {row.get('rank', 'N/A')}",
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
        )

        ax.text(
            0.05,
            0.73,
            f"Anomaly score: {anomaly_score}",
            transform=ax.transAxes,
            fontsize=9,
        )

        ax.text(
            0.05,
            0.60,
            f"Best period: {period} d",
            transform=ax.transAxes,
            fontsize=9,
        )

        ax.text(
            0.05,
            0.47,
            f"Transit score: {transit_score}",
            transform=ax.transAxes,
            fontsize=9,
        )

        ax.text(
            0.05,
            0.34,
            f"Planet candidate: {is_candidate}",
            transform=ax.transAxes,
            fontsize=9,
        )

        if pd.notna(error) and str(error).strip():
            ax.text(
                0.05,
                0.20,
                f"Error: {error}",
                transform=ax.transAxes,
                fontsize=8,
            )

        ax.text(
            0.05,
            0.06,
            f"File: {Path(filepath).name}",
            transform=ax.transAxes,
            fontsize=7,
        )

    plt.suptitle(
        "Representative High-Ranking Candidates — Error Analysis",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()

    save_figure(
        fig,
        "Figure_10_Error_Analysis",
    )


# ============================================================
# FIGURE — SYNTHETIC RECOVERY
# ============================================================

def figure_recovery():
    print_header(
        "Recovery by synthetic anomaly type"
    )

    names = list(
        RECOVERY_DATA.keys()
    )

    recovered = np.array([
        RECOVERY_DATA[x][0]
        for x in names
    ])

    total = np.array([
        RECOVERY_DATA[x][1]
        for x in names
    ])

    rates = (
        recovered /
        total
    ) * 100.0

    x = np.arange(
        len(names)
    )

    fig = plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        x,
        rates,
        marker="o",
        linewidth=2.5,
        markersize=7,
    )

    for i, rate in enumerate(
        rates
    ):

        plt.annotate(
            f"{recovered[i]}/{total[i]}\n"
            f"{rate:.2f}%",
            (
                x[i],
                rate,
            ),
            xytext=(
                0,
                10,
            ),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    plt.xticks(
        x,
        names,
        rotation=22,
        ha="right",
    )

    plt.xlabel(
        "Synthetic Anomaly Type"
    )

    plt.ylabel(
        "Recovery Rate (%)"
    )

    plt.title(
        "Recovery by Synthetic Anomaly Type — Top 1,000",
        fontsize=13,
        fontweight="bold",
    )

    plt.ylim(
        0,
        max(
            10,
            rates.max() * 1.25,
        ),
    )

    plt.grid(
        alpha=0.2,
    )

    plt.tight_layout()

    save_figure(
        fig,
        "Figure_Recovery_By_Anomaly_Type",
    )


# ============================================================
# FIGURE — SCORE DISTRIBUTION
# ============================================================

def figure_score_distribution(
    scores,
    filepaths,
):
    print_header(
        "Anomaly-score distribution"
    )

    if filepaths is None:
        print(
            "[!] Filepaths unavailable."
        )
        return

    types = np.array([
        infer_synthetic_type(x)
        for x in filepaths
    ])

    order = [
        "Normal",
        "Micro-transit",
        "Hot-Jupiter transit",
        "Stellar flare",
        "Eclipsing binary",
        "Multi-flare burst",
    ]

    data = []
    labels = []

    for type_name in order:

        subset = scores[
            types == type_name
        ]

        if len(subset) == 0:
            continue

        data.append(
            subset
        )

        labels.append(
            type_name
        )

    if not data:
        print(
            "[!] No score groups found."
        )
        return

    fig = plt.figure(
        figsize=(12, 6)
    )

    parts = plt.violinplot(
        data,
        positions=np.arange(
            len(data)
        ),
        showmedians=True,
        showextrema=False,
    )

    for body in parts["bodies"]:
        body.set_alpha(0.55)

    plt.xticks(
        np.arange(
            len(labels)
        ),
        labels,
        rotation=22,
        ha="right",
    )

    plt.ylabel(
        "Anomaly Score"
    )

    plt.title(
        "Anomaly-Score Distribution by Data Type",
        fontsize=13,
        fontweight="bold",
    )

    plt.grid(
        axis="y",
        alpha=0.2,
    )

    plt.tight_layout()

    save_figure(
        fig,
        "Figure_Score_Distribution",
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print()
    print("=" * 78)
    print(
        "LightAnomaly v3 — Final Figure Generator"
    )
    print("=" * 78)

    (
        embeddings,
        filepaths,
        scores_df,
        phase_df,
    ) = load_project_data()

    (
        embeddings,
        filepaths,
        scores,
    ) = align_embedding_data(
        embeddings,
        filepaths,
        scores_df,
    )

    # --------------------------------------------------------
    # Figure 7
    # --------------------------------------------------------

    figure_7_umap(
        embeddings,
        filepaths,
        scores,
    )

    # --------------------------------------------------------
    # Figure 8
    # --------------------------------------------------------

    ls_result = figure_8_lomb_scargle(
        phase_df,
    )

    # --------------------------------------------------------
    # Figure 9
    # --------------------------------------------------------

    figure_9_phase_fold(
        ls_result,
    )

    # --------------------------------------------------------
    # Figure 10
    # --------------------------------------------------------

    figure_10_error_analysis(
        phase_df,
        scores_df,
    )

    # --------------------------------------------------------
    # Synthetic recovery
    # --------------------------------------------------------

    figure_recovery()

    # --------------------------------------------------------
    # Score distribution
    # --------------------------------------------------------

    figure_score_distribution(
        scores,
        filepaths,
    )

    print()
    print("=" * 78)
    print("DONE")
    print("=" * 78)
    print(
        f"Output directory:\n"
        f"{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    np.random.seed(
        RANDOM_SEED
    )

    main()