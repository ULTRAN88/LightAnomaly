#!/usr/bin/env python3
"""
LightAnomaly v3 — One-File Canonical Evaluation + Publication Figure Pipeline
=============================================================================

This script is the SINGLE source of truth for the current host-free evaluation.

It intentionally does NOT use any previous:
    Results/anomaly_scores_v3.csv
    Results/all_metrics_v3.csv
    Results/umap_cache_v3.npy
    Results/paper_figures/*
    Results/phase_fold_results.csv

Those files are treated as stale artifacts.

It recomputes everything from:
    Datasets/Kepler_Processed/
    Datasets/Anomalies/
    Models/best_model_v3.pt

No retraining is performed.

Canonical evaluation
--------------------
FULL POPULATION:
    165,306 normal + 25,000 synthetic anomalies = 190,306

DIRECT ALGORITHM COMPARISON:
    SAME deterministic balanced subset:
        25,000 normal + 25,000 synthetic anomalies = 50,000

Eight algorithms:
    A. Full Pipeline
    B. CNN Only
    C. CNN + BiLSTM
    D. CNN + Transformer
    E. Autoencoder Only
    F. KNN Only
    G. Isolation Forest
    H. Statistical Baseline

Important methodological fixes
------------------------------
1. Rebuilds embeddings and scores from the current checkpoint.
2. Uses NO Real_Planets directory and fails if .npy files remain there.
3. Uses the paper's stated score:
       recon_norm = min-max(reconstruction error)
       knn_norm   = min-max(KNN distance)
       final      = 0.8*recon_norm + 0.2*knn_norm
   No hidden log transform is used.
4. Uses Euclidean latent-space KNN, matching the paper's generic
   "distance in latent space" description.
5. Uses CONVENTIONAL pooled-standard-deviation Cohen's d.
6. Computes empirical ROC curves from actual per-sample scores for all
   eight algorithms on exactly the same balanced 50k subset.
   No AUC-to-ROC curve fabrication.
7. Computes recovery from the exact same full-population Full Pipeline
   score vector used for P@K.
8. UMAP is run from the exact current full-model embeddings and a fixed
   deterministic sample seed.
9. Lomb–Scargle is generated ONLY when a raw candidate with real time +
   flux data is found. The script never fabricates physical time from a
   1-D processed flux array for a paper figure.
10. All outputs are placed in:
       Results/final_host_free/

Run
---
From the LightAnomaly project root:

    python evaluate_host_free_all_in_one.py

Required dependencies
---------------------
numpy, pandas, torch, scipy, scikit-learn, matplotlib, umap-learn, astropy

The project root must contain model_v3.py because the trained model class is
loaded from that module.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.interpolate import interp1d
from scipy.stats import skew, kurtosis

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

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


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parent

PROCESSED_DIR = ROOT / "Datasets" / "Kepler_Processed"
ANOMALY_DIR = ROOT / "Datasets" / "Anomalies"
REAL_PLANETS_DIR = ROOT / "Datasets" / "Real_Planets"
MODEL_PATH = ROOT / "Models" / "best_model_v3.pt"

OUT_DIR = ROOT / "Results" / "final_host_free"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIXED_LEN = 4096
LATENT_DIM = 128
KNN_K = 10
BATCH_SIZE = 256

RANDOM_SEED = 42

RECON_WEIGHT = 0.8
KNN_WEIGHT = 0.2

EXPECTED_NORMAL = 165_306
EXPECTED_SYNTHETIC_ANOMALIES = 25_000
EXPECTED_TOTAL = EXPECTED_NORMAL + EXPECTED_SYNTHETIC_ANOMALIES

BALANCED_N_PER_CLASS = 25_000
BALANCED_TOTAL = BALANCED_N_PER_CLASS * 2

TOP_KS = [20, 50, 100, 200, 500, 1000]

SYNTHETIC_TYPES = [
    "micro_transit",
    "hot_jupiter",
    "flare",
    "eclipse",
    "multi_flare",
]

ALGORITHMS = [
    "A. Full Pipeline",
    "B. CNN Only",
    "C. CNN + BiLSTM",
    "D. CNN + Transformer",
    "E. Autoencoder Only",
    "F. KNN Only",
    "G. Isolation Forest",
    "H. Statistical Baseline",
]

# UMAP
UMAP_MAX_POINTS = 60_000
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.15
UMAP_METRIC = "cosine"

# Periodicity search
PERIOD_MIN_DAYS = 0.2
PERIOD_MAX_DAYS = 400.0
PERIODOGRAM_POINTS = 20_000

# Search these locations for REAL raw time + flux candidate files.
# Add your raw Kepler archive directory here if it is outside the project root.
RAW_SEARCH_ROOTS = [
    ROOT / "Datasets",
    ROOT,
]

# Prefer the highest-ranked normal/background candidate for the periodicity
# figure, so the figure is not merely a synthetic-injection example.
PERIODICITY_NORMAL_CANDIDATE_SEARCH = 100


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def npy_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() == ".npy"
    )


def normalize01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    mn = float(np.min(values))
    mx = float(np.max(values))
    if mx <= mn:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - mn) / (mx - mn)).astype(np.float32)


def safe_load_flux(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=True)

    # The evaluation datasets are expected to be simple 1-D flux arrays.
    # Support a benign wrapper only if it can be reduced to one numeric vector.
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        try:
            obj = arr.item()
        except Exception:
            obj = None
        if isinstance(obj, dict):
            for key in ("flux", "FLUX", "Flux", "pdcsap_flux", "normalized_flux"):
                if key in obj:
                    arr = np.asarray(obj[key])
                    break

    arr = np.asarray(arr).reshape(-1).astype(np.float32)

    valid = np.isfinite(arr)
    if valid.sum() < 2:
        raise ValueError(f"Insufficient finite samples: {path}")

    if not valid.all():
        x = np.arange(len(arr), dtype=np.float32)
        arr = np.interp(x, x[valid], arr[valid]).astype(np.float32)

    if len(arr) != FIXED_LEN:
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, FIXED_LEN)
        arr = interp1d(
            x_old,
            arr,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
        )(x_new).astype(np.float32)

    return arr


def load_flux_batch(paths: list[Path]) -> np.ndarray:
    return np.stack([safe_load_flux(p) for p in paths], axis=0).astype(np.float32)


# =============================================================================
# DATASET
# =============================================================================

def infer_synthetic_type(filename: str) -> str:
    name = Path(filename).name.lower()
    checks = [
        ("micro_transit_", "micro_transit"),
        ("hot_jupiter_", "hot_jupiter"),
        ("flare_", "flare"),
        ("eclipse_", "eclipse"),
        ("multi_flare_", "multi_flare"),
    ]
    for prefix, subtype in checks:
        if name.startswith(prefix):
            return subtype
    return "unknown"


def build_evaluation_records() -> list[dict]:
    normal_files = npy_files(PROCESSED_DIR)
    anomaly_files = npy_files(ANOMALY_DIR)

    if REAL_PLANETS_DIR.exists():
        planet_files = npy_files(REAL_PLANETS_DIR)
    else:
        planet_files = []

    banner("1. DATASET AUDIT")

    if planet_files:
        raise RuntimeError(
            f"STOP: {len(planet_files):,} .npy files remain in "
            f"{REAL_PLANETS_DIR}. The host-free experiment requires ZERO "
            f"planet-host evaluation files."
        )

    if not normal_files:
        raise RuntimeError(f"No normal .npy files found: {PROCESSED_DIR}")
    if not anomaly_files:
        raise RuntimeError(f"No synthetic anomaly .npy files found: {ANOMALY_DIR}")

    overlap = {p.name for p in normal_files} & {p.name for p in anomaly_files}
    if overlap:
        sample = sorted(overlap)[:5]
        raise RuntimeError(
            f"Filename overlap between normal/anomaly datasets: {len(overlap):,}. "
            f"Examples: {sample}"
        )

    unknown = [p for p in anomaly_files if infer_synthetic_type(p.name) == "unknown"]
    if unknown:
        raise RuntimeError(
            f"{len(unknown):,} anomaly files do not match the five expected "
            f"synthetic prefixes. Example: {unknown[:5]}"
        )

    records: list[dict] = []

    for p in normal_files:
        records.append({
            "path": p,
            "filepath": p.name,
            "label": 0,
            "subtype": "normal",
        })

    for p in anomaly_files:
        records.append({
            "path": p,
            "filepath": p.name,
            "label": 1,
            "subtype": infer_synthetic_type(p.name),
        })

    n_normal = sum(r["label"] == 0 for r in records)
    n_anomaly = sum(r["label"] == 1 for r in records)
    total = len(records)

    print(f"Normal                    : {n_normal:,}")
    print(f"Synthetic anomalies       : {n_anomaly:,}")
    print("Confirmed planet hosts   : 0")
    print(f"TOTAL                     : {total:,}")
    print(f"Expected total            : {EXPECTED_TOTAL:,}")
    print(f"Anomaly fraction          : {n_anomaly / total:.6%}")

    if n_normal != EXPECTED_NORMAL:
        raise RuntimeError(
            f"Expected {EXPECTED_NORMAL:,} normal curves but found {n_normal:,}."
        )

    if n_anomaly != EXPECTED_SYNTHETIC_ANOMALIES:
        raise RuntimeError(
            f"Expected {EXPECTED_SYNTHETIC_ANOMALIES:,} synthetic anomalies "
            f"but found {n_anomaly:,}."
        )

    if total != EXPECTED_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL:,} total curves but found {total:,}."
        )

    subtype_counts = {
        subtype: sum(r["subtype"] == subtype for r in records)
        for subtype in SYNTHETIC_TYPES
    }
    print("\nSynthetic subtype counts:")
    for subtype, count in subtype_counts.items():
        print(f"  {subtype:<16} {count:,}")

    for subtype, count in subtype_counts.items():
        if count != 5_000:
            raise RuntimeError(
                f"Synthetic subtype {subtype} has {count:,}; expected 5,000."
            )

    pd.DataFrame(records).drop(columns=["path"]).to_csv(
        OUT_DIR / "evaluation_records.csv",
        index=False,
    )

    return records


# =============================================================================
# MODEL
# =============================================================================

def load_model(device: torch.device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {MODEL_PATH}")

    sys.path.insert(0, str(ROOT))
    from model_v3 import HybridAnomalyNet

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = HybridAnomalyNet().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    banner("2. MODEL")

    print(f"Checkpoint : {MODEL_PATH}")
    print(f"SHA-256    : {file_hash(MODEL_PATH)}")
    print(f"Epoch      : {checkpoint.get('epoch', '?')}")
    print(f"Val loss   : {checkpoint.get('val_loss', float('nan'))}")
    print(f"Device     : {device}")

    return model


# =============================================================================
# FULL MODEL INFERENCE
# =============================================================================

def infer_full_model(
    model: nn.Module,
    records: list[dict],
    device: torch.device,
):
    banner("3. FULL MODEL INFERENCE")

    n = len(records)
    embeddings = np.zeros((n, LATENT_DIM), dtype=np.float32)
    recon_errors = np.zeros(n, dtype=np.float32)

    mse = nn.MSELoss(reduction="none")

    t0 = time.time()

    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)

        paths = [r["path"] for r in records[start:end]]
        flux = load_flux_batch(paths)

        x = torch.from_numpy(flux[:, None, :]).to(device)

        with torch.no_grad():
            z, recon, _projection = model(x)
            err = mse(recon, x).mean(dim=(1, 2))

        z_np = z.detach().cpu().numpy()
        err_np = err.detach().cpu().numpy()

        if z_np.shape[1] != LATENT_DIM:
            raise RuntimeError(
                f"Checkpoint latent dimension is {z_np.shape[1]}, "
                f"but script expects {LATENT_DIM}."
            )

        embeddings[start:end] = z_np.astype(np.float32)
        recon_errors[start:end] = err_np.astype(np.float32)

        del flux, x, z, recon, err
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if end == n or end % (BATCH_SIZE * 20) == 0:
            print(
                f"  {end:>8,}/{n:,} "
                f"({100 * end / n:5.1f}%)"
            )

    print(f"Elapsed: {time.time() - t0:.1f}s")

    np.save(OUT_DIR / "all_embeddings_v3.npy", embeddings)
    np.save(
        OUT_DIR / "all_filepaths_v3.npy",
        np.array([r["filepath"] for r in records], dtype=object),
    )
    np.save(OUT_DIR / "reconstruction_errors_v3.npy", recon_errors)

    return embeddings, recon_errors


# =============================================================================
# FULL-POPULATION KNN + FINAL SCORE
# =============================================================================

def compute_full_scores(
    embeddings: np.ndarray,
    recon_errors: np.ndarray,
):
    banner("4. FULL-POPULATION ANOMALY SCORE")

    t0 = time.time()

    nn_index = NearestNeighbors(
        n_neighbors=KNN_K + 1,
        metric="euclidean",
        n_jobs=-1,
    )

    nn_index.fit(embeddings)

    distances, _ = nn_index.kneighbors(embeddings)

    # First neighbor is the point itself.
    knn_distance = distances[:, 1:KNN_K + 1].mean(axis=1).astype(np.float32)

    # Exactly matches the paper's stated score construction:
    # min-max reconstruction + min-max KNN, then weighted combination.
    recon_norm = normalize01(recon_errors)
    knn_norm = normalize01(knn_distance)
    final_score = (
        RECON_WEIGHT * recon_norm +
        KNN_WEIGHT * knn_norm
    ).astype(np.float32)

    print(f"KNN metric     : Euclidean")
    print(f"KNN k          : {KNN_K}")
    print(f"Recon weight   : {RECON_WEIGHT}")
    print(f"KNN weight     : {KNN_WEIGHT}")
    print(f"Score range    : {final_score.min():.6f} - {final_score.max():.6f}")
    print(f"Elapsed        : {time.time() - t0:.1f}s")

    return knn_distance, recon_norm, knn_norm, final_score


# =============================================================================
# LABELS
# =============================================================================

def arrays_from_records(records: list[dict]):
    labels = np.asarray([r["label"] for r in records], dtype=np.int32)
    subtypes = np.asarray([r["subtype"] for r in records], dtype=object)
    paths = np.asarray([r["filepath"] for r in records], dtype=object)
    return labels, subtypes, paths


# =============================================================================
# METRICS
# =============================================================================

def conventional_cohens_d(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> float:
    normal = scores[y_true == 0].astype(np.float64)
    anomaly = scores[y_true == 1].astype(np.float64)

    if len(normal) < 2 or len(anomaly) < 2:
        return float("nan")

    s0 = np.std(normal, ddof=1)
    s1 = np.std(anomaly, ddof=1)

    pooled = math.sqrt(
        (
            (len(normal) - 1) * s0**2 +
            (len(anomaly) - 1) * s1**2
        )
        / (len(normal) + len(anomaly) - 2)
    )

    if pooled == 0:
        return 0.0

    return float((np.mean(anomaly) - np.mean(normal)) / pooled)


def ranking_metrics(
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    subtypes: np.ndarray,
    scope: str,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float32)

    if len(y_true) != len(scores):
        raise RuntimeError(
            f"{name}: y/score length mismatch "
            f"{len(y_true)} vs {len(scores)}"
        )

    if np.unique(y_true).size != 2:
        raise RuntimeError(f"{name}: both classes are required.")

    auc_score = float(roc_auc_score(y_true, scores))
    ap = float(average_precision_score(y_true, scores))
    base_rate = float(y_true.mean())
    lift = float(ap / base_rate)

    d = conventional_cohens_d(y_true, scores)

    order = np.argsort(scores)[::-1]
    total_pos = int(y_true.sum())

    result = {
        "algorithm": name,
        "scope": scope,
        "n_eval": int(len(y_true)),
        "n_normal": int((y_true == 0).sum()),
        "n_anomaly": int((y_true == 1).sum()),
        "base_rate": base_rate,
        "auc_roc": auc_score,
        "avg_precision": ap,
        "lift": lift,
        "cohens_d": d,
        "normal_mean": float(scores[y_true == 0].mean()),
        "anomaly_mean": float(scores[y_true == 1].mean()),
    }

    top1000 = order[:min(1000, len(order))]

    for k in TOP_KS:
        if k > len(order):
            continue

        topk = order[:k]
        tp = int(y_true[topk].sum())
        precision = tp / k
        recall = tp / total_pos if total_pos > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        result[f"precision@{k}"] = precision
        result[f"recall@{k}"] = recall
        result[f"f1@{k}"] = f1

    # Exact subtype recovery within the same top-1000 ranking.
    subtype_results = {}
    top_subtypes = subtypes[top1000]

    for subtype in SYNTHETIC_TYPES:
        total = int((subtypes == subtype).sum())
        found = int((top_subtypes == subtype).sum())
        rate = found / total if total else float("nan")
        subtype_results[subtype] = {
            "total": total,
            "found": found,
            "rate": rate,
        }

    result["subtype_recovery"] = subtype_results

    return result


def result_to_flat_row(result: dict) -> dict:
    row = {
        "algorithm": result["algorithm"],
        "scope": result["scope"],
        "n_eval": result["n_eval"],
        "n_normal": result["n_normal"],
        "n_anomaly": result["n_anomaly"],
        "base_rate": result["base_rate"],
        "auc_roc": result["auc_roc"],
        "avg_precision": result["avg_precision"],
        "lift": result["lift"],
        "cohens_d": result["cohens_d"],
        "normal_mean": result["normal_mean"],
        "anomaly_mean": result["anomaly_mean"],
    }

    for k in TOP_KS:
        for metric in ("precision", "recall", "f1"):
            row[f"{metric}@{k}"] = result.get(
                f"{metric}@{k}",
                np.nan,
            )

    for subtype in SYNTHETIC_TYPES:
        recovery = result["subtype_recovery"].get(subtype)
        row[f"recovery_{subtype}"] = (
            recovery["rate"] if recovery else np.nan
        )
        row[f"found_{subtype}"] = (
            recovery["found"] if recovery else np.nan
        )

    return row


# =============================================================================
# FAIR BALANCED SAMPLE
# =============================================================================

def select_balanced_indices(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)

    normal_idx = np.where(labels == 0)[0]
    anomaly_idx = np.where(labels == 1)[0]

    if len(normal_idx) < BALANCED_N_PER_CLASS:
        raise RuntimeError("Not enough normal observations for balanced set.")

    if len(anomaly_idx) < BALANCED_N_PER_CLASS:
        raise RuntimeError("Not enough anomaly observations for balanced set.")

    chosen_normal = rng.choice(
        normal_idx,
        BALANCED_N_PER_CLASS,
        replace=False,
    )

    chosen_anomaly = rng.choice(
        anomaly_idx,
        BALANCED_N_PER_CLASS,
        replace=False,
    )

    idx = np.sort(np.concatenate([chosen_normal, chosen_anomaly]))

    if len(idx) != BALANCED_TOTAL:
        raise RuntimeError("Balanced subset size is incorrect.")

    return idx


# =============================================================================
# COMPONENT ABLATIONS
# =============================================================================

class CNNOnlyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            nn.Conv1d(1, 32, 7, 2, 3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, 5, 2, 2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, 3, 2, 1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 256, 3, 2, 1),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )

    def forward(self, x):
        return self.cnn_blocks(x).mean(dim=-1)


class CNNBiLSTMEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            nn.Conv1d(1, 32, 7, 2, 3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, 5, 2, 2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, 3, 2, 1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 256, 3, 2, 1),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.proj = nn.Linear(512, 256)

    def forward(self, x):
        x = self.cnn_blocks(x).permute(0, 2, 1)
        x, _ = self.bilstm(x)
        x = self.proj(x).mean(dim=1)
        return x


class CNNTransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            nn.Conv1d(1, 32, 7, 2, 3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, 5, 2, 2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, 3, 2, 1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 256, 3, 2, 1),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=4,
        )
        self.pos_embedding = nn.Embedding(256, 256)

    def forward(self, x):
        x = self.cnn_blocks(x).permute(0, 2, 1)
        pos = torch.arange(
            x.size(1),
            device=x.device,
        ).unsqueeze(0)
        x = x + self.pos_embedding(pos)
        x = self.transformer(x)
        return x.mean(dim=1)


def copy_matching_weights(
    target: nn.Module,
    source: nn.Module,
) -> tuple[int, int]:
    target_state = target.state_dict()
    source_state = source.state_dict()

    matched = 0
    for key, value in source_state.items():
        if key in target_state and target_state[key].shape == value.shape:
            target_state[key] = value
            matched += 1

    target.load_state_dict(target_state)
    return matched, len(source_state)


def component_embeddings(
    encoder: nn.Module,
    fluxes: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    encoder.eval()
    outputs = []

    with torch.no_grad():
        for start in range(0, len(fluxes), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(fluxes))
            x = torch.from_numpy(
                fluxes[start:end, None, :]
            ).to(device)

            z = encoder(x)
            outputs.append(z.detach().cpu().numpy())

            del x, z
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return np.concatenate(outputs, axis=0).astype(np.float32)


def own_space_knn_scores(embedding: np.ndarray) -> np.ndarray:
    nn_index = NearestNeighbors(
        n_neighbors=KNN_K + 1,
        metric="euclidean",
        n_jobs=-1,
    )
    nn_index.fit(embedding)
    distances, _ = nn_index.kneighbors(embedding)
    raw = distances[:, 1:KNN_K + 1].mean(axis=1)

    return normalize01(raw)


def statistical_features(fluxes: np.ndarray) -> np.ndarray:
    features = []

    for flux in fluxes:
        mean = float(np.mean(flux))
        std = float(np.std(flux))

        if std > 0:
            outlier_fraction = float(
                np.mean(np.abs(flux - mean) > 3.0 * std)
            )
        else:
            outlier_fraction = 0.0

        features.append([
            mean,
            std,
            float(np.min(flux)),
            float(np.max(flux)),
            float(np.max(flux) - np.min(flux)),
            float(skew(flux)),
            float(kurtosis(flux)),
            float(np.sqrt(np.mean(flux**2))),
            outlier_fraction,
            float(np.percentile(flux, 99) - np.percentile(flux, 1)),
        ])

    return np.asarray(features, dtype=np.float32)


def create_component_scores(
    model: nn.Module,
    balanced_paths: list[Path],
    balanced_y: np.ndarray,
    balanced_subtypes: np.ndarray,
    device: torch.device,
):
    banner("5. FAIR 50,000-SAMPLE ALGORITHM COMPARISON")

    print(
        f"Balanced set: {BALANCED_N_PER_CLASS:,} normal + "
        f"{BALANCED_N_PER_CLASS:,} synthetic anomalies = "
        f"{BALANCED_TOTAL:,}"
    )

    fluxes = load_flux_batch(balanced_paths)

    full_encoder = model.encoder

    cnn = CNNOnlyEncoder().to(device)
    m_cnn, t_cnn = copy_matching_weights(
        cnn.cnn_blocks,
        full_encoder.cnn_blocks,
    )

    bilstm = CNNBiLSTMEncoder().to(device)
    m_b1, t_b1 = copy_matching_weights(
        bilstm.cnn_blocks,
        full_encoder.cnn_blocks,
    )
    m_b2, t_b2 = copy_matching_weights(
        bilstm.bilstm,
        full_encoder.bilstm,
    )
    m_b3, t_b3 = copy_matching_weights(
        bilstm.proj,
        full_encoder.lstm_proj,
    )

    transformer = CNNTransformerEncoder().to(device)
    m_t1, t_t1 = copy_matching_weights(
        transformer.cnn_blocks,
        full_encoder.cnn_blocks,
    )
    m_t2, t_t2 = copy_matching_weights(
        transformer.transformer,
        full_encoder.transformer,
    )
    m_t3, t_t3 = copy_matching_weights(
        transformer.pos_embedding,
        full_encoder.pos_embedding,
    )

    print(
        f"CNN weights           : {m_cnn}/{t_cnn}"
    )
    print(
        f"BiLSTM weights        : "
        f"CNN {m_b1}/{t_b1}, "
        f"LSTM {m_b2}/{t_b2}, "
        f"proj {m_b3}/{t_b3}"
    )
    print(
        f"Transformer weights   : "
        f"CNN {m_t1}/{t_t1}, "
        f"TF {m_t2}/{t_t2}, "
        f"pos {m_t3}/{t_t3}"
    )

    print("\nComputing CNN-only embedding...")
    emb_cnn = component_embeddings(cnn, fluxes, device)
    score_cnn = own_space_knn_scores(emb_cnn)

    print("Computing CNN+BiLSTM embedding...")
    emb_bilstm = component_embeddings(bilstm, fluxes, device)
    score_bilstm = own_space_knn_scores(emb_bilstm)

    print("Computing CNN+Transformer embedding...")
    emb_transformer = component_embeddings(transformer, fluxes, device)
    score_transformer = own_space_knn_scores(emb_transformer)

    print("Computing statistical baseline...")
    stats = statistical_features(fluxes)
    stats_scaled = StandardScaler().fit_transform(stats)

    stat_if = IsolationForest(
        n_estimators=200,
        contamination=0.5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    stat_if.fit(stats_scaled)
    score_stat = normalize01(-stat_if.score_samples(stats_scaled))

    del fluxes, stats, stats_scaled
    del emb_cnn, emb_bilstm, emb_transformer
    del cnn, bilstm, transformer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "B. CNN Only": score_cnn,
        "C. CNN + BiLSTM": score_bilstm,
        "D. CNN + Transformer": score_transformer,
        "H. Statistical Baseline": score_stat,
    }


# =============================================================================
# ROC CURVES
# =============================================================================

def save_empirical_roc_curves(
    registry: dict[str, tuple[np.ndarray, np.ndarray]],
):
    banner("6. EMPIRICAL ROC CURVES — ALL EIGHT ALGORITHMS")

    rows = []

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.0,
        label="Random baseline (AUC=0.5000)",
    )

    for name in ALGORITHMS:
        y_true, scores = registry[name]

        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_value = roc_auc_score(y_true, scores)

        safe = (
            name.replace(".", "")
            .replace("+", "plus")
            .replace(" ", "_")
        )

        pd.DataFrame({
            "algorithm": name,
            "fpr": fpr,
            "tpr": tpr,
        }).to_csv(
            OUT_DIR / f"roc_{safe}.csv",
            index=False,
        )

        for x, y in zip(fpr, tpr):
            rows.append({
                "algorithm": name,
                "fpr": float(x),
                "tpr": float(y),
            })

        linewidth = 2.8 if name == "A. Full Pipeline" else 1.6

        ax.plot(
            fpr,
            tpr,
            linewidth=linewidth,
            label=f"{name} (AUC={auc_value:.4f})",
        )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        "LightAnomaly v3 — Empirical ROC Curves\n"
        "All Algorithms on the Same Balanced 50,000-Observation Evaluation Set",
        fontweight="bold",
    )
    ax.grid(alpha=0.25)
    ax.legend(
        loc="lower right",
        fontsize=8,
        framealpha=0.95,
    )
    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "roc_curves_all_eight_balanced_50000.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "roc_curves_all_eight_balanced_50000.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    pd.DataFrame(rows).to_csv(
        OUT_DIR / "roc_curves_all_eight_balanced_50000.csv",
        index=False,
    )

    print(
        f"Saved: {OUT_DIR / 'roc_curves_all_eight_balanced_50000.png'}"
    )


# =============================================================================
# RECOVERY
# =============================================================================

def save_full_pipeline_recovery(
    records: list[dict],
    full_score: np.ndarray,
):
    banner("7. FULL PIPELINE SYNTHETIC ANOMALY RECOVERY")

    labels, subtypes, filepaths = arrays_from_records(records)
    order = np.argsort(full_score)[::-1]
    top1000 = order[:1000]

    rows = []

    for subtype in SYNTHETIC_TYPES:
        total = int((subtypes == subtype).sum())
        found = int((subtypes[top1000] == subtype).sum())

        rows.append({
            "anomaly_type": subtype,
            "recovered_top1000": found,
            "total": total,
            "recovery_rate": found / total,
            "recovery_percent": 100.0 * found / total,
        })

    recovery_df = pd.DataFrame(rows)
    recovery_df.to_csv(
        OUT_DIR / "recovery_by_synthetic_type.csv",
        index=False,
    )

    if int(recovery_df["recovered_top1000"].sum()) > 1000:
        raise RuntimeError("Recovery counts exceed 1,000, which is impossible.")

    # The exact top-1000 anomaly count must agree with P@1000.
    top1000_anomaly_count = int(labels[top1000].sum())

    recovery_sum = int(
        recovery_df["recovered_top1000"].sum()
    )

    # Since only five synthetic anomaly subtypes exist, these should match
    # exactly.
    if recovery_sum != top1000_anomaly_count:
        raise RuntimeError(
            f"Recovery mismatch: subtype sum={recovery_sum}, "
            f"top1000 anomaly count={top1000_anomaly_count}."
        )

    print(recovery_df.to_string(index=False))
    print(f"\nTop-1000 anomalies: {top1000_anomaly_count}")

    # Main paper figure: line chart, not bars.
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(recovery_df))

    ax.plot(
        x,
        recovery_df["recovery_percent"].to_numpy(),
        marker="o",
        linewidth=2,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Micro-transit",
            "Hot-Jupiter",
            "Stellar flare",
            "Eclipsing binary",
            "Multi-flare burst",
        ],
        rotation=15,
        ha="right",
    )
    ax.set_ylabel("Recovery in Top 1000 (%)")
    ax.set_xlabel("Synthetic anomaly type")
    ax.set_title(
        "LightAnomaly v3 — Top-1000 Recovery by Synthetic Anomaly Type",
        fontweight="bold",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "recovery_by_synthetic_anomaly_type.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "recovery_by_synthetic_anomaly_type.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    return recovery_df


# =============================================================================
# UMAP
# =============================================================================

def save_umap(
    embeddings: np.ndarray,
    scores: np.ndarray,
    records: list[dict],
):
    banner("8. UMAP")

    if not UMAP_AVAILABLE:
        print(
            "[WARN] umap-learn is not installed. "
            "Run: pip install umap-learn"
        )
        return

    total = len(records)
    rng = np.random.default_rng(RANDOM_SEED)

    if total > UMAP_MAX_POINTS:
        idx = np.sort(
            rng.choice(
                total,
                UMAP_MAX_POINTS,
                replace=False,
            )
        )
    else:
        idx = np.arange(total)

    plot_embeddings = embeddings[idx]
    plot_scores = scores[idx]
    plot_subtypes = np.asarray(
        [records[i]["subtype"] for i in idx],
        dtype=object,
    )

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_SEED,
        transform_seed=RANDOM_SEED,
    )

    coords = reducer.fit_transform(plot_embeddings)

    np.save(
        OUT_DIR / "umap_coordinates.npy",
        coords,
    )

    umap_df = pd.DataFrame({
        "filepath": [records[i]["filepath"] for i in idx],
        "label": [records[i]["label"] for i in idx],
        "subtype": plot_subtypes,
        "anomaly_score": plot_scores,
        "UMAP_1": coords[:, 0],
        "UMAP_2": coords[:, 1],
    })

    umap_df.to_csv(
        OUT_DIR / "umap_coordinates.csv",
        index=False,
    )

    # Score-colored
    fig, ax = plt.subplots(figsize=(11, 8))

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=plot_scores,
        cmap="plasma",
        s=3,
        alpha=0.45,
        linewidths=0,
        rasterized=True,
    )

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Anomaly Score")

    ax.set_xlabel("UMAP Dimension 1")
    ax.set_ylabel("UMAP Dimension 2")
    ax.set_title(
        "LightAnomaly v3 — UMAP Latent Embedding Space",
        fontweight="bold",
    )
    ax.grid(alpha=0.12)

    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "umap_by_anomaly_score.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "umap_by_anomaly_score.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    # Type-colored — primary paper visualization
    fig, ax = plt.subplots(figsize=(11, 8))

    order = [
        "normal",
        *SYNTHETIC_TYPES,
    ]

    labels_for_plot = {
        "normal": "Normal",
        "micro_transit": "Micro-transit",
        "hot_jupiter": "Hot-Jupiter transit",
        "flare": "Stellar flare",
        "eclipse": "Eclipsing binary",
        "multi_flare": "Multi-flare burst",
    }

    for subtype in order:
        mask = plot_subtypes == subtype
        if not np.any(mask):
            continue

        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=3,
            alpha=0.4,
            label=labels_for_plot[subtype],
            rasterized=True,
        )

    ax.set_xlabel("UMAP Dimension 1")
    ax.set_ylabel("UMAP Dimension 2")
    ax.set_title(
        "LightAnomaly v3 — UMAP by Data Type",
        fontweight="bold",
    )
    ax.legend(
        fontsize=8,
        markerscale=3,
    )
    ax.grid(alpha=0.12)

    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "umap_by_data_type.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "umap_by_data_type.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    print(
        f"UMAP points used: {len(idx):,}/{total:,}"
    )


# =============================================================================
# RAW LIGHT CURVE SUPPORT FOR PERIODICITY
# =============================================================================

def find_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    normalized = {
        str(c).strip().lower().replace(" ", "_"): c
        for c in df.columns
    }

    for candidate in candidates:
        key = str(candidate).strip().lower().replace(" ", "_")
        if key in normalized:
            return normalized[key]

    return None


def load_raw_time_flux(path: Path):
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)

        time_col = find_column(
            df,
            [
                "time",
                "time_days",
                "t",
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

        if not time_col or not flux_col:
            raise ValueError(
                f"Cannot identify time/flux columns in {path.name}"
            )

        time_values = pd.to_numeric(
            df[time_col],
            errors="coerce",
        ).to_numpy(dtype=float)

        flux_values = pd.to_numeric(
            df[flux_col],
            errors="coerce",
        ).to_numpy(dtype=float)

        return clean_time_flux(
            time_values,
            flux_values,
        )

    if suffix in {".fits", ".fit"}:
        if not ASTROPY_FITS_AVAILABLE:
            raise RuntimeError("astropy FITS support is unavailable.")

        with fits.open(path) as hdul:
            table = hdul[1].data
            names = list(table.names)

            time_col = None
            flux_col = None

            for candidate in ["TIME", "time", "Time"]:
                if candidate in names:
                    time_col = candidate
                    break

            for candidate in [
                "PDCSAP_FLUX",
                "SAP_FLUX",
                "FLUX",
                "flux",
            ]:
                if candidate in names:
                    flux_col = candidate
                    break

            if time_col is None or flux_col is None:
                raise ValueError(
                    f"Cannot identify TIME/FLUX in {path.name}"
                )

            return clean_time_flux(
                np.asarray(table[time_col], dtype=float),
                np.asarray(table[flux_col], dtype=float),
            )

    # Never use a 1-D processed .npy as physical time + flux.
    raise ValueError(
        "Only CSV/FITS raw files with explicit time + flux are accepted "
        "for the publication Lomb–Scargle figure."
    )


def clean_time_flux(
    time_values: np.ndarray,
    flux_values: np.ndarray,
):
    n = min(len(time_values), len(flux_values))
    time_values = np.asarray(time_values[:n], dtype=float)
    flux_values = np.asarray(flux_values[:n], dtype=float)

    valid = (
        np.isfinite(time_values)
        & np.isfinite(flux_values)
    )

    time_values = time_values[valid]
    flux_values = flux_values[valid]

    if len(time_values) < 30:
        raise ValueError("Fewer than 30 valid observations.")

    order = np.argsort(time_values)
    time_values = time_values[order]
    flux_values = flux_values[order]

    unique_time, unique_idx = np.unique(
        time_values,
        return_index=True,
    )

    time_values = unique_time
    flux_values = flux_values[unique_idx]

    if len(time_values) < 30:
        raise ValueError("Too few unique timestamps.")

    baseline = float(np.median(flux_values))

    if not np.isfinite(baseline) or baseline == 0:
        raise ValueError("Invalid flux baseline.")

    normalized_flux = (
        flux_values - baseline
    ) / baseline

    return time_values, normalized_flux


def search_raw_candidate_by_basename(
    basename: str,
):
    matches = []

    for root in RAW_SEARCH_ROOTS:
        root = Path(root)
        if not root.exists():
            continue

        for suffix in (".csv", ".fits", ".fit"):
            try:
                direct = root / (Path(basename).stem + suffix)
                if direct.exists():
                    matches.append(direct)
            except Exception:
                pass

        # Recursive search by exact stem.
        for suffix in (".csv", ".fits", ".fit"):
            try:
                matches.extend(root.rglob(Path(basename).stem + suffix))
            except Exception:
                continue

    # De-duplicate while keeping order.
    seen = set()
    unique_matches = []
    for p in matches:
        p = p.resolve()
        if p not in seen:
            seen.add(p)
            unique_matches.append(p)

    return unique_matches


def select_raw_candidate(
    records: list[dict],
    full_score: np.ndarray,
):
    order = np.argsort(full_score)[::-1]

    checked = 0

    for idx in order:
        # Prefer an unlabeled/background Kepler star.
        if records[idx]["label"] != 0:
            continue

        checked += 1
        if checked > PERIODICITY_NORMAL_CANDIDATE_SEARCH:
            break

        basename = records[idx]["filepath"]
        matches = search_raw_candidate_by_basename(basename)

        for candidate in matches:
            try:
                t, f = load_raw_time_flux(candidate)

                return {
                    "record_index": int(idx),
                    "raw_path": candidate,
                    "time": t,
                    "flux": f,
                    "search_rank": int(
                        np.where(order == idx)[0][0]
                    ) + 1,
                }
            except Exception:
                continue

    return None


# =============================================================================
# LOMB–SCARGLE + PHASE FOLDING
# =============================================================================

def save_periodicity_figures(
    records: list[dict],
    full_score: np.ndarray,
):
    banner("9. LOMB–SCARGLE + PHASE FOLDING")

    if not ASTROPY_AVAILABLE:
        reason = "astropy is not installed."
        print(f"[WARN] {reason}")
        (OUT_DIR / "periodicity_skipped.txt").write_text(
            reason,
            encoding="utf-8",
        )
        return None

    selected = select_raw_candidate(
        records,
        full_score,
    )

    if selected is None:
        reason = (
            "No high-ranking normal/background candidate with an actual "
            "raw CSV/FITS time+flux file was found. No fabricated "
            "periodogram or physical time axis was generated."
        )
        print(f"[WARN] {reason}")
        (OUT_DIR / "periodicity_skipped.txt").write_text(
            reason,
            encoding="utf-8",
        )
        return None

    idx = selected["record_index"]
    candidate_path = selected["raw_path"]
    time_values = selected["time"]
    flux_values = selected["flux"]
    candidate_score = float(full_score[idx])
    candidate_rank = selected["search_rank"]

    duration = float(
        time_values.max() - time_values.min()
    )

    if duration <= 0:
        reason = "Candidate has invalid time baseline."
        print(f"[WARN] {reason}")
        (OUT_DIR / "periodicity_skipped.txt").write_text(
            reason,
            encoding="utf-8",
        )
        return None

    dt = np.diff(time_values)
    dt = dt[np.isfinite(dt) & (dt > 0)]

    if len(dt) == 0:
        reason = "Candidate has no valid cadence intervals."
        print(f"[WARN] {reason}")
        (OUT_DIR / "periodicity_skipped.txt").write_text(
            reason,
            encoding="utf-8",
        )
        return None

    cadence = float(np.median(dt))

    min_period = max(
        PERIOD_MIN_DAYS,
        cadence * 5.0,
    )

    max_period = min(
        PERIOD_MAX_DAYS,
        duration / 2.0,
    )

    if max_period <= min_period:
        reason = (
            f"Invalid period search interval: "
            f"{min_period:.5f} to {max_period:.5f} days."
        )
        print(f"[WARN] {reason}")
        (OUT_DIR / "periodicity_skipped.txt").write_text(
            reason,
            encoding="utf-8",
        )
        return None

    periods = np.linspace(
        min_period,
        max_period,
        PERIODOGRAM_POINTS,
    )

    frequencies = 1.0 / periods

    ls = LombScargle(
        time_values,
        flux_values,
    )

    power = ls.power(
        frequencies,
    )

    best_idx = int(
        np.argmax(power)
    )

    best_period = float(
        periods[best_idx]
    )

    best_power = float(
        power[best_idx]
    )

    # Save periodogram data.
    pd.DataFrame({
        "frequency_per_day": frequencies,
        "period_days": periods,
        "power": power,
    }).to_csv(
        OUT_DIR / "lomb_scargle_periodogram.csv",
        index=False,
    )

    # Figure 1: raw light curve + periodogram.
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 8),
    )

    axes[0].plot(
        time_values,
        flux_values,
        ".",
        markersize=2,
    )
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Normalized Flux")
    axes[0].set_title(
        f"High-Ranking Kepler Candidate — Rank #{candidate_rank}\n"
        f"{candidate_path.name}",
        fontweight="bold",
    )
    axes[0].grid(alpha=0.2)

    axes[1].plot(
        periods,
        power,
        linewidth=1.3,
    )
    axes[1].axvline(
        best_period,
        linestyle="--",
        linewidth=1.4,
    )
    axes[1].annotate(
        f"Best P = {best_period:.5f} d",
        xy=(
            best_period,
            best_power,
        ),
        xytext=(10, 10),
        textcoords="offset points",
    )
    axes[1].set_xlabel("Period (days)")
    axes[1].set_ylabel("Lomb–Scargle Power")
    axes[1].set_title(
        "Lomb–Scargle Periodogram",
        fontweight="bold",
    )
    axes[1].grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "lomb_scargle_periodogram.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "lomb_scargle_periodogram.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    # Phase folding.
    t0 = float(
        np.min(time_values)
    )

    phase = (
        (time_values - t0) / best_period
    ) % 1.0

    phase = (
        (phase + 0.5) % 1.0
    ) - 0.5

    order = np.argsort(phase)
    phase_sorted = phase[order]
    flux_sorted = flux_values[order]

    bins = np.linspace(-0.5, 0.5, 101)
    centers = 0.5 * (
        bins[:-1] + bins[1:]
    )

    medians = np.full(
        len(centers),
        np.nan,
        dtype=np.float64,
    )

    for i in range(len(centers)):
        mask = (
            (phase_sorted >= bins[i])
            & (phase_sorted < bins[i + 1])
        )
        if mask.sum() >= 3:
            medians[i] = float(
                np.median(
                    flux_sorted[mask]
                )
            )

    valid = np.isfinite(medians)

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    ax.scatter(
        phase_sorted,
        flux_sorted,
        s=5,
        alpha=0.30,
        label="Observations",
        rasterized=True,
    )

    if valid.sum() >= 3:
        ax.plot(
            centers[valid],
            medians[valid],
            linewidth=2.0,
            label="Binned median",
        )

    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=1.0,
        alpha=0.6,
    )

    ax.set_xlim(
        -0.5,
        0.5,
    )

    ax.set_xlabel("Orbital Phase")
    ax.set_ylabel("Normalized Flux")
    ax.set_title(
        f"Phase-Folded High-Ranking Candidate\n"
        f"P = {best_period:.5f} d",
        fontweight="bold",
    )
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT_DIR / "phase_folded_candidate.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "phase_folded_candidate.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    result = {
        "filepath": records[idx]["filepath"],
        "raw_candidate": str(candidate_path),
        "rank": candidate_rank,
        "anomaly_score": candidate_score,
        "n_points": len(time_values),
        "time_baseline_days": duration,
        "median_cadence_days": cadence,
        "best_period_days": best_period,
        "best_power": best_power,
    }

    pd.DataFrame([result]).to_csv(
        OUT_DIR / "periodicity_summary.csv",
        index=False,
    )

    print(
        f"Candidate   : {candidate_path}"
    )
    print(
        f"Rank        : #{candidate_rank}"
    )
    print(
        f"Period      : {best_period:.6f} days"
    )
    print(
        f"LS power    : {best_power:.6f}"
    )

    return result


# =============================================================================
# SCORE DISTRIBUTION + TOP 1000
# =============================================================================

def save_score_distribution(
    labels: np.ndarray,
    final_score: np.ndarray,
):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        final_score[labels == 0],
        bins=100,
        alpha=0.60,
        density=True,
        label="Normal",
    )

    ax.hist(
        final_score[labels == 1],
        bins=100,
        alpha=0.60,
        density=True,
        label="Synthetic anomalies",
    )

    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title(
        "LightAnomaly v3 — Host-Free Anomaly Score Distribution",
        fontweight="bold",
    )
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        OUT_DIR / "score_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_DIR / "score_distribution.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_top1000(
    records: list[dict],
    final_score: np.ndarray,
    recon_errors: np.ndarray,
    knn_distance: np.ndarray,
):
    order = np.argsort(final_score)[::-1]
    top = order[:1000]

    rows = []

    for rank, idx in enumerate(top, start=1):
        rows.append({
            "rank": rank,
            "filepath": records[idx]["filepath"],
            "label": records[idx]["label"],
            "subtype": records[idx]["subtype"],
            "anomaly_score": float(final_score[idx]),
            "recon_error": float(recon_errors[idx]),
            "knn_distance": float(knn_distance[idx]),
        })

    pd.DataFrame(rows).to_csv(
        OUT_DIR / "top1000_full_pipeline.csv",
        index=False,
    )


# =============================================================================
# REPORT
# =============================================================================

def format_result_line(result: dict) -> str:
    return (
        f"{result['algorithm']:<28} "
        f"AUC={result['auc_roc']:.4f}  "
        f"AP={result['avg_precision']:.4f}  "
        f"Lift={result['lift']:.2f}  "
        f"d={result['cohens_d']:.3f}  "
        f"P@100={result.get('precision@100', np.nan):.4f}  "
        f"P@1000={result.get('precision@1000', np.nan):.4f}"
    )


def save_consistency_report(
    records: list[dict],
    full_results: list[dict],
    balanced_results: list[dict],
    recovery_df: pd.DataFrame,
    periodicity: Optional[dict],
):
    labels, _subtypes, _paths = arrays_from_records(records)

    lines = [
        "LightAnomaly v3 — FINAL HOST-FREE EVALUATION",
        "=" * 88,
        "",
        "Canonical dataset:",
        f"  Normal                   : {int((labels == 0).sum()):,}",
        f"  Synthetic anomalies      : {int((labels == 1).sum()):,}",
        "  Confirmed planet hosts   : 0",
        f"  Total                    : {len(labels):,}",
        f"  Expected total           : {EXPECTED_TOTAL:,}",
        f"  Anomaly fraction         : {labels.mean():.6%}",
        "",
        "Canonical Full Pipeline score:",
        "  reconstruction score     : min-max normalized reconstruction error",
        "  KNN score                : min-max normalized Euclidean kNN distance",
        f"  k                        : {KNN_K}",
        f"  weights                  : {RECON_WEIGHT:.2f} reconstruction + {KNN_WEIGHT:.2f} KNN",
        "  combined score           : 0.8*reconstruction + 0.2*KNN",
        "",
        "Direct algorithm comparison:",
        f"  balanced normal          : {BALANCED_N_PER_CLASS:,}",
        f"  balanced anomaly        : {BALANCED_N_PER_CLASS:,}",
        f"  balanced total           : {BALANCED_TOTAL:,}",
        "",
        "Full-population algorithms:",
    ]

    for result in full_results:
        lines.append("  " + format_result_line(result))

    lines += [
        "",
        "Balanced all-eight comparison:",
    ]

    for result in balanced_results:
        lines.append("  " + format_result_line(result))

    lines += [
        "",
        "Synthetic recovery from the EXACT full-population Full Pipeline ranking:",
    ]

    for _, row in recovery_df.iterrows():
        lines.append(
            f"  {row['anomaly_type']:<16} "
            f"{int(row['recovered_top1000']):>4}/"
            f"{int(row['total']):<5} "
            f"{row['recovery_percent']:.3f}%"
        )

    top1000_total = int(
        recovery_df["recovered_top1000"].sum()
    )

    lines += [
        f"  Top-1000 synthetic anomaly count : {top1000_total}",
    ]

    if periodicity:
        lines += [
            "",
            "Lomb–Scargle / phase-folding:",
            f"  Candidate                 : {periodicity['raw_candidate']}",
            f"  Rank                      : #{periodicity['rank']}",
            f"  Best period (days)        : {periodicity['best_period_days']:.6f}",
            f"  Best power                : {periodicity['best_power']:.6f}",
        ]
    else:
        lines += [
            "",
            "Lomb–Scargle / phase-folding:",
            "  No physical-time raw candidate was available.",
            "  No fabricated periodogram was produced.",
        ]

    (OUT_DIR / "FINAL_EVALUATION_REPORT.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    seed_everything()

    banner(
        "LightAnomaly v3 — ONE-FILE CANONICAL HOST-FREE EVALUATION"
    )

    print(
        "NO RETRAINING. Existing checkpoint only.\n"
        "ALL stale evaluation outputs are ignored/replaced."
    )

    # -------------------------------------------------------------------------
    # 1. Dataset
    # -------------------------------------------------------------------------
    records = build_evaluation_records()
    labels, subtypes, filepaths = arrays_from_records(records)

    # -------------------------------------------------------------------------
    # 2. Model
    # -------------------------------------------------------------------------
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = load_model(device)

    # -------------------------------------------------------------------------
    # 3. Full model inference
    # -------------------------------------------------------------------------
    embeddings, recon_errors = infer_full_model(
        model,
        records,
        device,
    )

    # -------------------------------------------------------------------------
    # 4. Canonical full score
    # -------------------------------------------------------------------------
    knn_distance, recon_norm, knn_norm, full_score = compute_full_scores(
        embeddings,
        recon_errors,
    )

    # Save canonical per-sample score table.
    canonical_scores = pd.DataFrame({
        "filepath": filepaths,
        "label": labels,
        "subtype": subtypes,
        "recon_error": recon_errors,
        "recon_norm": recon_norm,
        "knn_distance": knn_distance,
        "knn_norm": knn_norm,
        "anomaly_score": full_score,
    })

    canonical_scores = canonical_scores.sort_values(
        "anomaly_score",
        ascending=False,
    ).reset_index(drop=True)

    canonical_scores.insert(
        0,
        "rank",
        np.arange(1, len(canonical_scores) + 1),
    )

    canonical_scores.to_csv(
        OUT_DIR / "anomaly_scores_canonical_v3.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # 5. Full-population metrics
    # -------------------------------------------------------------------------
    full_results = []

    score_full_registry = {
        "A. Full Pipeline": full_score,
        "E. Autoencoder Only": recon_norm,
        "F. KNN Only": knn_norm,
    }

    # Full-population Isolation Forest on the full learned embedding space.
    full_if = IsolationForest(
        n_estimators=200,
        contamination=float(labels.mean()),
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    full_if.fit(embeddings)
    score_if_full = normalize01(
        -full_if.score_samples(embeddings)
    )
    score_full_registry["G. Isolation Forest"] = score_if_full

    for name, score in score_full_registry.items():
        full_results.append(
            ranking_metrics(
                name=name,
                y_true=labels,
                scores=score,
                subtypes=subtypes,
                scope="full_population_190306",
            )
        )

    # -------------------------------------------------------------------------
    # 6. Balanced identical subset
    # -------------------------------------------------------------------------
    balanced_idx = select_balanced_indices(labels)

    balanced_paths = [
        records[i]["path"]
        for i in balanced_idx
    ]

    y_balanced = labels[balanced_idx]
    subtypes_balanced = subtypes[balanced_idx]

    if int((y_balanced == 0).sum()) != BALANCED_N_PER_CLASS:
        raise RuntimeError("Balanced normal count is incorrect.")
    if int((y_balanced == 1).sum()) != BALANCED_N_PER_CLASS:
        raise RuntimeError("Balanced anomaly count is incorrect.")

    # Save deterministic balanced membership.
    pd.DataFrame({
        "filepath": [records[i]["filepath"] for i in balanced_idx],
        "label": y_balanced,
        "subtype": subtypes_balanced,
    }).to_csv(
        OUT_DIR / "balanced_50000_membership.csv",
        index=False,
    )

    # Eight algorithms must all have a score vector of length 50,000.
    registry: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # A/E/F/G come from the full population but are restricted to the exact
    # same balanced rows for the direct comparison.
    registry["A. Full Pipeline"] = (
        y_balanced,
        full_score[balanced_idx],
    )
    registry["E. Autoencoder Only"] = (
        y_balanced,
        recon_norm[balanced_idx],
    )
    registry["F. KNN Only"] = (
        y_balanced,
        knn_norm[balanced_idx],
    )
    registry["G. Isolation Forest"] = (
        y_balanced,
        score_if_full[balanced_idx],
    )

    # B/C/D/H are computed on the exact same balanced observations.
    component_scores = create_component_scores(
        model=model,
        balanced_paths=balanced_paths,
        balanced_y=y_balanced,
        balanced_subtypes=subtypes_balanced,
        device=device,
    )

    for name, score in component_scores.items():
        if len(score) != BALANCED_TOTAL:
            raise RuntimeError(
                f"{name}: expected {BALANCED_TOTAL:,} scores, got {len(score):,}"
            )
        registry[name] = (
            y_balanced,
            score,
        )

    if set(registry) != set(ALGORITHMS):
        missing = set(ALGORITHMS) - set(registry)
        raise RuntimeError(
            f"ROC registry missing algorithms: {sorted(missing)}"
        )

    balanced_results = []

    for name in ALGORITHMS:
        y_true, score = registry[name]

        balanced_results.append(
            ranking_metrics(
                name=name,
                y_true=y_true,
                scores=score,
                subtypes=subtypes_balanced,
                scope="balanced_50000_same_samples",
            )
        )

    # Save flat metric tables.
    pd.DataFrame(
        [result_to_flat_row(r) for r in full_results]
    ).to_csv(
        OUT_DIR / "metrics_full_population.csv",
        index=False,
    )

    pd.DataFrame(
        [result_to_flat_row(r) for r in balanced_results]
    ).to_csv(
        OUT_DIR / "metrics_all_eight_balanced_50000.csv",
        index=False,
    )

    # Save a human-readable comparison table.
    comparison_rows = []

    for result in balanced_results:
        comparison_rows.append({
            "Algorithm": result["algorithm"],
            "ROC-AUC": result["auc_roc"],
            "Average Precision": result["avg_precision"],
            "Lift": result["lift"],
            "Cohen's d": result["cohens_d"],
            "Precision@100": result["precision@100"],
            "Precision@1000": result["precision@1000"],
            "F1@100": result["f1@100"],
            "F1@1000": result["f1@1000"],
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df = comparison_df.sort_values(
        "ROC-AUC",
        ascending=False,
    ).reset_index(drop=True)

    comparison_df.to_csv(
        OUT_DIR / "algorithm_comparison_balanced_50000.csv",
        index=False,
    )

    # Save balanced score matrix for reproducibility.
    balanced_score_df = pd.DataFrame({
        "filepath": [records[i]["filepath"] for i in balanced_idx],
        "label": y_balanced,
        "subtype": subtypes_balanced,
    })

    for name in ALGORITHMS:
        balanced_score_df[name] = registry[name][1]

    balanced_score_df.to_csv(
        OUT_DIR / "balanced_all_eight_scores.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # 7. True empirical ROC curves
    # -------------------------------------------------------------------------
    save_empirical_roc_curves(registry)

    # -------------------------------------------------------------------------
    # 8. Recovery, score distribution, top1000
    # -------------------------------------------------------------------------
    recovery_df = save_full_pipeline_recovery(
        records,
        full_score,
    )

    save_score_distribution(
        labels,
        full_score,
    )

    save_top1000(
        records,
        full_score,
        recon_errors,
        knn_distance,
    )

    # -------------------------------------------------------------------------
    # 9. UMAP
    # -------------------------------------------------------------------------
    save_umap(
        embeddings,
        full_score,
        records,
    )

    # -------------------------------------------------------------------------
    # 10. Physical Lomb–Scargle / phase fold
    # -------------------------------------------------------------------------
    periodicity = save_periodicity_figures(
        records,
        full_score,
    )

    # -------------------------------------------------------------------------
    # 11. Final machine-readable manifest
    # -------------------------------------------------------------------------
    manifest = {
        "experiment": "LightAnomaly v3 host-free canonical evaluation",
        "retraining": False,
        "checkpoint": str(MODEL_PATH),
        "checkpoint_sha256": file_hash(MODEL_PATH),
        "normal_count": EXPECTED_NORMAL,
        "synthetic_anomaly_count": EXPECTED_SYNTHETIC_ANOMALIES,
        "planet_host_evaluation_count": 0,
        "total_count": EXPECTED_TOTAL,
        "balanced_per_class": BALANCED_N_PER_CLASS,
        "balanced_total": BALANCED_TOTAL,
        "fixed_length": FIXED_LEN,
        "latent_dim": LATENT_DIM,
        "knn_k": KNN_K,
        "knn_metric": "euclidean",
        "reconstruction_weight": RECON_WEIGHT,
        "knn_weight": KNN_WEIGHT,
        "cohens_d": "conventional pooled-SD Cohen's d",
        "roc_curve_type": "empirical per-sample ROC on the same balanced 50,000 samples",
        "synthetic_anomaly_types": SYNTHETIC_TYPES,
        "random_seed": RANDOM_SEED,
        "periodicity_uses_physical_time": bool(periodicity),
        "periodicity_result": periodicity,
        "output_directory": str(OUT_DIR),
    }

    (OUT_DIR / "evaluation_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # 12. Final report
    # -------------------------------------------------------------------------
    save_consistency_report(
        records,
        full_results,
        balanced_results,
        recovery_df,
        periodicity,
    )

    # -------------------------------------------------------------------------
    # 13. Console summary
    # -------------------------------------------------------------------------
    banner("FINAL SUMMARY")

    print(
        f"Dataset: {EXPECTED_TOTAL:,} "
        f"({EXPECTED_NORMAL:,} normal + "
        f"{EXPECTED_SYNTHETIC_ANOMALIES:,} synthetic anomalies)"
    )
    print("Planet-host evaluation rows: 0")

    print("\nFULL-POPULATION METRICS")
    for result in sorted(
        full_results,
        key=lambda x: x["auc_roc"],
        reverse=True,
    ):
        print("  " + format_result_line(result))

    print("\nALL-EIGHT BALANCED COMPARISON")
    for result in sorted(
        balanced_results,
        key=lambda x: x["auc_roc"],
        reverse=True,
    ):
        print("  " + format_result_line(result))

    print("\nFULL PIPELINE TOP-1000 RECOVERY")
    for _, row in recovery_df.iterrows():
        print(
            f"  {row['anomaly_type']:<16} "
            f"{int(row['recovered_top1000']):>4}/"
            f"{int(row['total']):<5} "
            f"{row['recovery_percent']:.3f}%"
        )

    print("\nOUTPUT DIRECTORY")
    print(f"  {OUT_DIR}")

    # Final hard checks.
    if len(records) != EXPECTED_TOTAL:
        raise RuntimeError("Final dataset count check failed.")

    if int((labels == 0).sum()) != EXPECTED_NORMAL:
        raise RuntimeError("Final normal count check failed.")

    if int((labels == 1).sum()) != EXPECTED_SYNTHETIC_ANOMALIES:
        raise RuntimeError("Final anomaly count check failed.")

    if len(registry) != 8:
        raise RuntimeError("Final eight-algorithm registry check failed.")

    print("\nALL CONSISTENCY CHECKS PASSED.")
    print("Use only the files under Results/final_host_free/ for the paper.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
