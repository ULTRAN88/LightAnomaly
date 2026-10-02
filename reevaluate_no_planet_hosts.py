"""
LightAnomaly v3 — COMPLETE HOST-FREE RE-EVALUATION PIPELINE
============================================================

Purpose
-------
Re-evaluate the trained LightAnomaly v3 checkpoint after removing all
confirmed-planet-host files from the evaluation population.

IMPORTANT
---------
- NO RETRAINING is performed.
- The existing Models/best_model_v3.pt checkpoint is reused.
- Datasets/Real_Planets is NOT used.
- The evaluation population must therefore be:
      165,306 normal + 25,000 synthetic anomalies = 190,306 total
  for the user's current dataset.
- This script FAILS if Real_Planets contains .npy files, so stale planet
  data cannot silently enter the evaluation.

Outputs
-------
Results/host_free/
  metrics_all.csv
  metrics_full_population.csv
  metrics_balanced_roc.csv
  roc_curves_all_algorithms.png
  roc_curves_all_algorithms.csv
  recovery_full_pipeline.csv
  recovery_by_synthetic_anomaly_type.png
  ranking_top1000.csv
  score_distribution.png
  umap_embeddings.csv
  umap_embeddings.png
  lomb_scargle_periodogram_top_candidate.png
  phase_fold_top_candidate.png
  periodicity_results.csv
  evaluation_summary.txt

The ROC comparison is made on the SAME balanced subset:
  25,000 normal + 25,000 synthetic anomalies = 50,000 samples.

Full-population metrics are additionally reported for:
  A Full Pipeline
  E Autoencoder Only
  F KNN Only
  G Isolation Forest
on all 190,306 samples.

Run
---
python reevaluate_no_planet_hosts_full.py
"""

from __future__ import annotations

import gc
import os
import random
import time
from pathlib import Path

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
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    import umap
    UMAP_AVAILABLE = True
except Exception:
    UMAP_AVAILABLE = False

try:
    from astropy.timeseries import LombScargle
    ASTROPY_AVAILABLE = True
except Exception:
    ASTROPY_AVAILABLE = False

from model_v3 import HybridAnomalyNet


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent

PROCESSED_DIR = ROOT / "Datasets" / "Kepler_Processed"
ANOMALY_DIR = ROOT / "Datasets" / "Anomalies"
REAL_PLANETS_DIR = ROOT / "Datasets" / "Real_Planets"
MODEL_PATH = ROOT / "Models" / "best_model_v3.pt"

OUT_DIR = ROOT / "Results" / "host_free"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIXED_LEN = 4096
LATENT_DIM = 128
KNN_K = 10

FULL_BATCH_SIZE = 512
COMPONENT_BATCH_SIZE = 256

RANDOM_SEED = 42
BALANCED_ANOMALIES = 25000
BALANCED_NORMALS = 25000

RECON_WEIGHT = 0.80
KNN_WEIGHT = 0.20

TOP_KS = [20, 50, 100, 200, 500, 1000]

PERIOD_MIN_DAYS = 1.0
PERIOD_MAX_DAYS = 400.0
CADENCE_MIN = 30.0

UMAP_MAX_POINTS = 20000
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1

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


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# COMPONENT ENCODERS
# ============================================================

class CNNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, s: int, p: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, k, s, p)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CNNOnlyEncoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1, 32, 7, 2, 3),
            CNNBlock(32, 64, 5, 2, 2),
            CNNBlock(64, 128, 3, 2, 1),
            CNNBlock(128, 256, 3, 2, 1),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, x):
        return self.bottleneck(self.pool(self.cnn_blocks(x)))


class CNNLSTMEncoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1, 32, 7, 2, 3),
            CNNBlock(32, 64, 5, 2, 2),
            CNNBlock(64, 128, 3, 2, 1),
            CNNBlock(128, 256, 3, 2, 1),
        )
        self.bilstm = nn.LSTM(
            256, 256, 2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.lstm_proj = nn.Linear(512, 256)
        self.bottleneck = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, x):
        x = self.cnn_blocks(x).permute(0, 2, 1)
        x, _ = self.bilstm(x)
        x = self.lstm_proj(x).mean(dim=1)
        return self.bottleneck(x)


class CNNTransformerEncoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1, 32, 7, 2, 3),
            CNNBlock(32, 64, 5, 2, 2),
            CNNBlock(64, 128, 3, 2, 1),
            CNNBlock(128, 256, 3, 2, 1),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=4)
        self.pos_embedding = nn.Embedding(256, 256)
        self.bottleneck = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, x):
        x = self.cnn_blocks(x).permute(0, 2, 1)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = x + self.pos_embedding(positions)
        x = self.transformer(x)
        return self.bottleneck(x.mean(dim=1))


def load_matching_weights(target_module: nn.Module, source_state_dict: dict) -> int:
    target_state = target_module.state_dict()
    matched = 0
    for key, value in source_state_dict.items():
        if key in target_state and target_state[key].shape == value.shape:
            target_state[key] = value
            matched += 1
    target_module.load_state_dict(target_state)
    return matched


# ============================================================
# DATASET DISCOVERY
# ============================================================

def npy_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix == ".npy")


def discover_dataset():
    normal_files = npy_files(PROCESSED_DIR)
    anomaly_files = npy_files(ANOMALY_DIR)
    planet_files = npy_files(REAL_PLANETS_DIR)

    if not normal_files:
        raise RuntimeError(f"No .npy files found in {PROCESSED_DIR}")
    if not anomaly_files:
        raise RuntimeError(f"No .npy files found in {ANOMALY_DIR}")

    if planet_files:
        raise RuntimeError(
            f"ABORTED: {len(planet_files):,} files still exist in "
            f"{REAL_PLANETS_DIR}. Delete/move that directory before running "
            f"the host-free evaluation."
        )

    normal_names = {p.name for p in normal_files}
    anomaly_names = {p.name for p in anomaly_files}
    overlap = normal_names & anomaly_names
    if overlap:
        raise RuntimeError(
            f"Duplicate filenames occur in normal and anomaly directories "
            f"({len(overlap):,} overlaps). Resolve before evaluation."
        )

    subtype = {}
    for p in anomaly_files:
        name = p.name
        subtype[name] = next(
            (t for t in SYNTHETIC_TYPES if name.startswith(t)),
            "unknown",
        )

    unknown = [p.name for p in anomaly_files if subtype[p.name] == "unknown"]
    if unknown:
        print(
            f"[WARN] {len(unknown):,} anomaly files do not match the expected "
            f"synthetic prefixes; they remain anomalies but are excluded from "
            f"type-specific recovery."
        )

    records = []
    for p in normal_files:
        records.append({"path": p, "label": 0, "subtype": "normal"})
    for p in anomaly_files:
        records.append({"path": p, "label": 1, "subtype": subtype[p.name]})

    print("\nDATASET SCOPE")
    print("-" * 70)
    print(f"Normal curves             : {len(normal_files):,}")
    print(f"Synthetic anomaly curves  : {len(anomaly_files):,}")
    print(f"Planet-host curves         : 0  (Real_Planets excluded)")
    print(f"Total evaluation curves    : {len(records):,}")
    print(
        f"Anomaly base rate         : "
        f"{len(anomaly_files)/len(records):.4%}"
    )

    return normal_files, anomaly_files, records


# ============================================================
# PREPROCESSING / FLUX LOADING
# ============================================================

def safe_load_flux(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32).reshape(-1)

    if not np.isfinite(arr).all():
        finite = np.isfinite(arr)
        if finite.sum() < 2:
            raise ValueError(f"Insufficient finite samples: {path}")
        idx = np.arange(len(arr))
        arr = np.interp(idx, idx[finite], arr[finite]).astype(np.float32)

    if len(arr) != FIXED_LEN:
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, FIXED_LEN)
        arr = interp1d(x_old, arr, kind="linear")(x_new).astype(np.float32)

    return arr


def load_batch(paths: list[Path]) -> np.ndarray:
    return np.stack([safe_load_flux(p) for p in paths], axis=0).astype(np.float32)


# ============================================================
# FULL MODEL SCORING
# ============================================================

def load_checkpoint(device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {MODEL_PATH}")

    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = HybridAnomalyNet().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print("\nMODEL")
    print("-" * 70)
    print(f"Checkpoint : {MODEL_PATH}")
    print(f"Epoch      : {ckpt.get('epoch', '?')}")
    print(f"Val loss   : {ckpt.get('val_loss', float('nan')):.6f}")
    print(f"Device     : {device}")

    return model, ckpt


def encode_full_population(model, records, device):
    n = len(records)
    embeddings = np.zeros((n, LATENT_DIM), dtype=np.float32)
    recon_errors = np.zeros(n, dtype=np.float32)

    top_flux_cache = {}

    print("\nFULL MODEL ENCODING")
    print("-" * 70)
    print(f"Encoding {n:,} evaluation curves...")

    mse = nn.MSELoss(reduction="none")

    for start in range(0, n, FULL_BATCH_SIZE):
        end = min(start + FULL_BATCH_SIZE, n)
        batch_records = records[start:end]
        paths = [r["path"] for r in batch_records]
        x_np = load_batch(paths)
        x = torch.from_numpy(x_np[:, None, :]).to(device)

        with torch.no_grad():
            z, recon, _ = model(x)
            err = mse(recon, x).mean(dim=(1, 2))

        embeddings[start:end] = z.cpu().numpy()
        recon_errors[start:end] = err.cpu().numpy()

        if end % (FULL_BATCH_SIZE * 20) == 0 or end == n:
            print(f"  {end:>8,}/{n:,} ({100*end/n:5.1f}%)")

        del x_np, x, z, recon, err
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Cache only the highest-scoring candidates later, not the whole dataset.
    return embeddings, recon_errors


# ============================================================
# SCORING HELPERS
# ============================================================

def norm01(arr):
    arr = np.asarray(arr, dtype=np.float32)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx <= mn:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def log_norm(arr, scale=1000.0):
    arr = np.maximum(np.asarray(arr, dtype=np.float32), 0.0)
    v = np.log1p(arr * scale)
    return norm01(v)


def knn_scores_full(embeddings):
    print("\nFULL KNN")
    print("-" * 70)
    nn_model = NearestNeighbors(
        n_neighbors=KNN_K + 1,
        algorithm="ball_tree",
        n_jobs=-1,
    )
    t0 = time.time()
    nn_model.fit(embeddings)
    distances, _ = nn_model.kneighbors(embeddings)
    raw = distances[:, 1:].mean(axis=1)
    print(f"KNN complete in {time.time()-t0:.1f}s")
    return norm01(raw), nn_model


def combined_score(recon_errors, knn_norm):
    return norm01(
        RECON_WEIGHT * log_norm(recon_errors) +
        KNN_WEIGHT * knn_norm
    )


def knn_within(embeddings):
    nn_model = NearestNeighbors(
        n_neighbors=KNN_K + 1,
        algorithm="auto",
        metric="cosine",
        n_jobs=-1,
    )
    nn_model.fit(embeddings)
    distances, _ = nn_model.kneighbors(embeddings)
    return norm01(distances[:, 1:].mean(axis=1))


def statistical_features(fluxes: np.ndarray) -> np.ndarray:
    out = np.zeros((len(fluxes), 10), dtype=np.float32)

    for i, flux in enumerate(fluxes):
        mean = float(np.mean(flux))
        std = float(np.std(flux))
        outlier_fraction = (
            float(np.mean(np.abs(flux - mean) > 3.0 * std))
            if std > 0 else 0.0
        )
        out[i] = [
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
        ]

    return out


# ============================================================
# METRICS
# ============================================================

def metric_dict(name, y_true, score, subtypes, scope):
    y_true = np.asarray(y_true, dtype=np.int32)
    score = np.asarray(score, dtype=np.float32)
    subtypes = np.asarray(subtypes)

    auc = float(roc_auc_score(y_true, score))
    ap = float(average_precision_score(y_true, score))
    base = float(np.mean(y_true))
    lift = ap / base if base > 0 else np.nan

    normal_scores = score[y_true == 0]
    anomaly_scores = score[y_true == 1]
    normal_std = float(np.std(normal_scores))
    cohens_d = (
        float(
            (np.mean(anomaly_scores) - np.mean(normal_scores))
            / normal_std
        )
        if normal_std > 0 else 0.0
    )

    rank = np.argsort(score)[::-1]
    row = {
        "algorithm": name,
        "scope": scope,
        "n_eval": len(y_true),
        "n_normal": int(np.sum(y_true == 0)),
        "n_anomaly": int(np.sum(y_true == 1)),
        "base_rate": base,
        "auc_roc": auc,
        "average_precision": ap,
        "lift": lift,
        "cohens_d": cohens_d,
        "normal_mean": float(np.mean(normal_scores)),
        "anomaly_mean": float(np.mean(anomaly_scores)),
    }

    for k in TOP_KS:
        if k > len(rank):
            continue
        top_labels = y_true[rank[:k]]
        tp = int(np.sum(top_labels))
        precision = tp / k
        recall = tp / max(1, int(np.sum(y_true)))
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )
        row[f"precision@{k}"] = precision
        row[f"recall@{k}"] = recall
        row[f"f1@{k}"] = f1

    return row


# ============================================================
# COMPONENT SCORE GENERATION
# ============================================================

def select_balanced_indices(labels, subtypes):
    rng = np.random.default_rng(RANDOM_SEED)

    labels = np.asarray(labels)
    anomaly_idx = np.where(labels == 1)[0]
    normal_idx = np.where(labels == 0)[0]

    n_each = min(
        BALANCED_ANOMALIES,
        BALANCED_NORMALS,
        len(anomaly_idx),
        len(normal_idx),
    )

    if n_each < 2:
        raise RuntimeError("Not enough normal/anomaly samples for balanced evaluation.")

    chosen_anomaly = rng.choice(anomaly_idx, n_each, replace=False)
    chosen_normal = rng.choice(normal_idx, n_each, replace=False)

    return np.sort(np.concatenate([chosen_anomaly, chosen_normal]))


def encode_component(encoder, paths, device):
    out = np.zeros((len(paths), LATENT_DIM), dtype=np.float32)

    encoder.eval()
    for start in range(0, len(paths), COMPONENT_BATCH_SIZE):
        end = min(start + COMPONENT_BATCH_SIZE, len(paths))
        x_np = load_batch(paths[start:end])
        x = torch.from_numpy(x_np[:, None, :]).to(device)

        with torch.no_grad():
            z = encoder(x)

        out[start:end] = z.cpu().numpy()

        del x_np, x, z
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def build_component_encoders(full_model, device):
    enc = full_model.encoder

    cnn = CNNOnlyEncoder().to(device)
    m1 = load_matching_weights(
        cnn.cnn_blocks,
        enc.cnn_blocks.state_dict(),
    )
    m2 = load_matching_weights(
        cnn.bottleneck,
        enc.bottleneck.state_dict(),
    )

    lstm = CNNLSTMEncoder().to(device)
    a1 = load_matching_weights(
        lstm.cnn_blocks,
        enc.cnn_blocks.state_dict(),
    )
    a2 = load_matching_weights(
        lstm.bilstm,
        enc.bilstm.state_dict(),
    )
    a3 = load_matching_weights(
        lstm.lstm_proj,
        enc.lstm_proj.state_dict(),
    )
    a4 = load_matching_weights(
        lstm.bottleneck,
        enc.bottleneck.state_dict(),
    )

    tf = CNNTransformerEncoder().to(device)
    b1 = load_matching_weights(
        tf.cnn_blocks,
        enc.cnn_blocks.state_dict(),
    )
    b2 = load_matching_weights(
        tf.transformer,
        enc.transformer.state_dict(),
    )
    b3 = load_matching_weights(
        tf.pos_embedding,
        enc.pos_embedding.state_dict(),
    )
    b4 = load_matching_weights(
        tf.bottleneck,
        enc.bottleneck.state_dict(),
    )

    print("\nABLATION WEIGHT TRANSFER")
    print("-" * 70)
    print(f"CNN-only         : CNN={m1}, bottleneck={m2}")
    print(f"CNN+BiLSTM       : CNN={a1}, LSTM={a2}, proj={a3}, bottleneck={a4}")
    print(f"CNN+Transformer  : CNN={b1}, TF={b2}, pos={b3}, bottleneck={b4}")

    return cnn, lstm, tf


# ============================================================
# ROC CURVES
# ============================================================

def save_roc_curves(roc_registry):
    rows = []

    plt.figure(figsize=(11, 8))

    for name, (y_true, score) in roc_registry.items():
        fpr, tpr, _ = roc_curve(y_true, score)
        auc = roc_auc_score(y_true, score)

        safe_name = name.replace(". ", "_").replace(" ", "_")
        tmp = pd.DataFrame({
            "algorithm": name,
            "fpr": fpr,
            "tpr": tpr,
        })
        tmp.to_csv(
            OUT_DIR / f"roc_{safe_name}.csv",
            index=False,
        )

        rows.extend(
            {"algorithm": name, "fpr": x, "tpr": y}
            for x, y in zip(fpr, tpr)
        )

        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.4f})")

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LightAnomaly — ROC Curves (Same Balanced Host-Free Evaluation Set)")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "roc_curves_all_algorithms.png", dpi=220)
    plt.close()

    pd.DataFrame(rows).to_csv(
        OUT_DIR / "roc_curves_all_algorithms.csv",
        index=False,
    )


# ============================================================
# RECOVERY
# ============================================================

def save_recovery_full_pipeline(records, full_score):
    labels = np.array([r["label"] for r in records], dtype=np.int32)
    subtypes = np.array([r["subtype"] for r in records])

    rank = np.argsort(full_score)[::-1]
    top = rank[:1000]
    top_subtypes = subtypes[top]

    rows = []
    for t in SYNTHETIC_TYPES:
        total = int(np.sum(subtypes == t))
        found = int(np.sum(top_subtypes == t))
        rate = found / total if total else np.nan
        rows.append({
            "anomaly_type": t,
            "total": total,
            "found_top1000": found,
            "recovery_rate": rate,
            "recovery_percent": 100.0 * rate if np.isfinite(rate) else np.nan,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "recovery_full_pipeline.csv", index=False)

    plt.figure(figsize=(10, 6))
    x = np.arange(len(df))
    plt.plot(
        x,
        df["recovery_percent"].values,
        marker="o",
        linewidth=2,
    )
    plt.xticks(x, df["anomaly_type"], rotation=20)
    plt.ylabel("Recovery in Top 1000 (%)")
    plt.xlabel("Synthetic anomaly type")
    plt.title("LightAnomaly — Top-1000 Recovery by Synthetic Anomaly Type")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        OUT_DIR / "recovery_by_synthetic_anomaly_type.png",
        dpi=220,
    )
    plt.close()

    return df


# ============================================================
# UMAP
# ============================================================

def create_umap(embeddings, records):
    if not UMAP_AVAILABLE:
        print("\n[WARN] umap-learn is not installed; UMAP skipped.")
        return None

    n = len(records)
    rng = np.random.default_rng(RANDOM_SEED)
    keep = min(UMAP_MAX_POINTS, n)

    if keep < n:
        idx = np.sort(rng.choice(n, keep, replace=False))
    else:
        idx = np.arange(n)

    emb = embeddings[idx]
    subtypes = np.array([records[i]["subtype"] for i in idx])

    print("\nUMAP")
    print("-" * 70)
    print(f"Points used : {len(idx):,}")

    reducer = umap.UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_components=2,
        random_state=RANDOM_SEED,
    )

    xy = reducer.fit_transform(emb)

    df = pd.DataFrame({
        "UMAP_1": xy[:, 0],
        "UMAP_2": xy[:, 1],
        "subtype": subtypes,
    })
    df.to_csv(OUT_DIR / "umap_embeddings.csv", index=False)

    plt.figure(figsize=(11, 8))

    # Plot normal first
    normal_mask = subtypes == "normal"
    plt.scatter(
        xy[normal_mask, 0],
        xy[normal_mask, 1],
        s=5,
        alpha=0.20,
        label="Normal",
    )

    for t in SYNTHETIC_TYPES:
        mask = subtypes == t
        if np.any(mask):
            plt.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=10,
                alpha=0.55,
                label=t,
            )

    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.title("LightAnomaly — Learned Embedding Space (Host-Free Evaluation)")
    plt.legend(fontsize=8, markerscale=1.5)
    plt.grid(alpha=0.20)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "umap_embeddings.png", dpi=220)
    plt.close()

    return df


# ============================================================
# LOMB-SCARGLE + PHASE FOLD
# ============================================================

def periodogram_and_phase_fold(records, full_score):
    if not ASTROPY_AVAILABLE:
        print("\n[WARN] astropy is not installed; Lomb–Scargle skipped.")
        return None

    rank = np.argsort(full_score)[::-1]

    # Try top-ranked candidates until one produces a valid periodogram.
    chosen = None
    for idx in rank[:100]:
        try:
            flux = safe_load_flux(records[idx]["path"])
            if len(flux) >= 100:
                chosen = (idx, flux)
                break
        except Exception:
            continue

    if chosen is None:
        print("[WARN] Could not load a candidate for periodogram.")
        return None

    idx, flux = chosen
    record = records[idx]
    filename = record["path"].name
    rank_number = int(np.where(rank == idx)[0][0]) + 1
    anomaly_score = float(full_score[idx])

    time_days = np.arange(FIXED_LEN, dtype=np.float64) * (CADENCE_MIN / 1440.0)

    freq_min = 1.0 / PERIOD_MAX_DAYS
    freq_max = 1.0 / PERIOD_MIN_DAYS

    ls = LombScargle(time_days, flux, normalization="psd")
    frequencies, power = ls.autopower(
        minimum_frequency=freq_min,
        maximum_frequency=freq_max,
        samples_per_peak=10,
    )
    periods = 1.0 / frequencies

    best_i = int(np.argmax(power))
    best_period = float(periods[best_i])
    best_power = float(power[best_i])

    # Save complete periodogram values.
    pd.DataFrame({
        "frequency_per_day": frequencies,
        "period_days": periods,
        "power": power,
    }).to_csv(
        OUT_DIR / "lomb_scargle_periodogram_values.csv",
        index=False,
    )

    plt.figure(figsize=(11, 6))
    plt.plot(periods, power, linewidth=1.0)
    plt.axvline(
        best_period,
        linestyle="--",
        linewidth=1.2,
        label=f"Best period = {best_period:.4f} d",
    )
    plt.xlabel("Period (days)")
    plt.ylabel("Lomb–Scargle Power")
    plt.title(
        f"Lomb–Scargle Periodogram — Rank #{rank_number} "
        f"{filename}"
    )
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        OUT_DIR / "lomb_scargle_periodogram_top_candidate.png",
        dpi=220,
    )
    plt.close()

    # Phase folding at best period.
    phase = (time_days / best_period) % 1.0
    order = np.argsort(phase)
    phase_sorted = phase[order]
    flux_sorted = flux[order]

    # 100-bin summary
    bins = np.linspace(0.0, 1.0, 101)
    centers = 0.5 * (bins[:-1] + bins[1:])
    binned = np.full(100, np.nan, dtype=np.float32)

    for i in range(100):
        mask = (phase_sorted >= bins[i]) & (phase_sorted < bins[i + 1])
        if mask.any():
            binned[i] = np.mean(flux_sorted[mask])

    valid = np.isfinite(binned)
    if valid.sum() >= 3:
        binned = np.interp(
            centers,
            centers[valid],
            binned[valid],
        )

    plt.figure(figsize=(11, 6))
    plt.scatter(
        phase_sorted,
        flux_sorted,
        s=2,
        alpha=0.20,
        rasterized=True,
        label="Raw folded points",
    )
    if np.isfinite(binned).any():
        plt.plot(
            centers,
            binned,
            linewidth=2.0,
            label="Binned phase curve",
        )
    plt.xlabel("Phase")
    plt.ylabel("Normalized Flux")
    plt.title(
        f"Phase-Folded Top Candidate — P={best_period:.4f} d"
    )
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        OUT_DIR / "phase_fold_top_candidate.png",
        dpi=220,
    )
    plt.close()

    result = {
        "filepath": filename,
        "rank": rank_number,
        "anomaly_score": anomaly_score,
        "best_period_days": best_period,
        "best_period_power": best_power,
        "label": record["label"],
        "subtype": record["subtype"],
    }

    pd.DataFrame([result]).to_csv(
        OUT_DIR / "periodicity_results.csv",
        index=False,
    )

    return result


# ============================================================
# TOP RANKINGS
# ============================================================

def save_top1000(records, full_score, recon_errors, knn_norm):
    rank = np.argsort(full_score)[::-1][:1000]

    rows = []
    for i, idx in enumerate(rank, start=1):
        r = records[idx]
        rows.append({
            "rank": i,
            "filepath": r["path"].name,
            "anomaly_score": float(full_score[idx]),
            "recon_error": float(recon_errors[idx]),
            "knn_score": float(knn_norm[idx]),
            "label": int(r["label"]),
            "subtype": r["subtype"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ranking_top1000.csv", index=False)
    return df


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    seed_everything()

    print("=" * 78)
    print("LightAnomaly v3 — HOST-FREE COMPLETE RE-EVALUATION")
    print("=" * 78)
    print("Existing checkpoint reused. NO TRAINING.")
    print("Real_Planets is completely excluded.")
    print("=" * 78)

    normal_files, anomaly_files, records = discover_dataset()

    expected_normal = 165306
    expected_anomaly = 25000
    expected_total = expected_normal + expected_anomaly

    if len(normal_files) != expected_normal:
        print(
            f"[WARN] Expected {expected_normal:,} normal curves but found "
            f"{len(normal_files):,}."
        )
    if len(anomaly_files) != expected_anomaly:
        print(
            f"[WARN] Expected {expected_anomaly:,} synthetic anomalies but "
            f"found {len(anomaly_files):,}."
        )

    print(
        f"\nCURRENT EVALUATION SIZE: {len(records):,} "
        f"(expected {expected_total:,})"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(device)

    # -----------------------------
    # Full model
    # -----------------------------
    embeddings, recon_errors = encode_full_population(
        model,
        records,
        device,
    )

    knn_norm, _ = knn_scores_full(embeddings)
    full_score = combined_score(recon_errors, knn_norm)

    labels_full = np.array([r["label"] for r in records], dtype=np.int32)
    subtypes_full = np.array([r["subtype"] for r in records])

    # -----------------------------
    # Full-population algorithms
    # -----------------------------
    metrics = []

    full_scores = {
        "A. Full Pipeline": full_score,
        "E. Autoencoder Only": log_norm(recon_errors),
        "F. KNN Only": knn_norm,
    }

    iso = IsolationForest(
        n_estimators=200,
        contamination=min(
            max(float(labels_full.mean()), 0.001),
            0.5,
        ),
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(embeddings)
    full_scores["G. Isolation Forest"] = norm01(-iso.score_samples(embeddings))

    for name, score in full_scores.items():
        metrics.append(
            metric_dict(
                name,
                labels_full,
                score,
                subtypes_full,
                "full_population_190306_target",
            )
        )

    # -----------------------------
    # Balanced sample for fair ROC
    # -----------------------------
    comp_idx = select_balanced_indices(labels_full, subtypes_full)
    y_bal = labels_full[comp_idx]
    subs_bal = subtypes_full[comp_idx]
    paths_bal = [records[i]["path"] for i in comp_idx]

    print("\nBALANCED ROC SET")
    print("-" * 70)
    print(f"Samples : {len(comp_idx):,}")
    print(f"Normal  : {np.sum(y_bal == 0):,}")
    print(f"Anomaly : {np.sum(y_bal == 1):,}")

    roc_registry = {}

    for name, score in full_scores.items():
        bal_score = score[comp_idx]
        roc_registry[name] = (y_bal, bal_score)
        metrics.append(
            metric_dict(
                name,
                y_bal,
                bal_score,
                subs_bal,
                "balanced_25000_per_class",
            )
        )

    # -----------------------------
    # Component ablations
    # -----------------------------
    cnn, lstm, tf = build_component_encoders(model, device)

    print("\nENCODING CNN ABLATION")
    emb_cnn = encode_component(cnn, paths_bal, device)
    score_cnn = knn_within(emb_cnn)

    print("ENCODING CNN+BiLSTM ABLATION")
    emb_lstm = encode_component(lstm, paths_bal, device)
    score_lstm = knn_within(emb_lstm)

    print("ENCODING CNN+TRANSFORMER ABLATION")
    emb_tf = encode_component(tf, paths_bal, device)
    score_tf = knn_within(emb_tf)

    # Statistical baseline
    print("COMPUTING STATISTICAL BASELINE")
    flux_bal = load_batch(paths_bal)
    stat = statistical_features(flux_bal)
    stat_scaled = StandardScaler().fit_transform(stat)

    stat_iso = IsolationForest(
        n_estimators=200,
        contamination=0.5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    stat_iso.fit(stat_scaled)
    score_stat = norm01(-stat_iso.score_samples(stat_scaled))

    component_scores = {
        "B. CNN Only": score_cnn,
        "C. CNN + BiLSTM": score_lstm,
        "D. CNN + Transformer": score_tf,
        "H. Statistical Baseline": score_stat,
    }

    for name, score in component_scores.items():
        roc_registry[name] = (y_bal, score)
        metrics.append(
            metric_dict(
                name,
                y_bal,
                score,
                subs_bal,
                "balanced_25000_per_class",
            )
        )

    # -----------------------------
    # Save all metrics
    # -----------------------------
    metrics_df = pd.DataFrame(metrics)
    metrics_df = metrics_df.sort_values(
        ["scope", "auc_roc"],
        ascending=[True, False],
    )

    metrics_df.to_csv(OUT_DIR / "metrics_all.csv", index=False)

    metrics_df[
        metrics_df["scope"] == "full_population_190306_target"
    ].to_csv(
        OUT_DIR / "metrics_full_population.csv",
        index=False,
    )

    metrics_df[
        metrics_df["scope"] == "balanced_25000_per_class"
    ].to_csv(
        OUT_DIR / "metrics_balanced_roc.csv",
        index=False,
    )

    # -----------------------------
    # ROC curves
    # -----------------------------
    save_roc_curves(roc_registry)

    # -----------------------------
    # Recovery
    # -----------------------------
    recovery_df = save_recovery_full_pipeline(records, full_score)

    # -----------------------------
    # Score distribution
    # -----------------------------
    plt.figure(figsize=(10, 6))
    plt.hist(
        full_score[labels_full == 0],
        bins=100,
        alpha=0.60,
        density=True,
        label="Normal",
    )
    plt.hist(
        full_score[labels_full == 1],
        bins=100,
        alpha=0.60,
        density=True,
        label="Synthetic anomalies",
    )
    plt.xlabel("Anomaly score")
    plt.ylabel("Density")
    plt.title("LightAnomaly — Host-Free Anomaly Score Distribution")
    plt.legend()
    plt.grid(alpha=0.20)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "score_distribution.png", dpi=220)
    plt.close()

    # -----------------------------
    # UMAP
    # -----------------------------
    create_umap(embeddings, records)

    # -----------------------------
    # Lomb–Scargle + phase folding
    # -----------------------------
    periodicity = periodogram_and_phase_fold(records, full_score)

    # -----------------------------
    # Top-1000
    # -----------------------------
    top_df = save_top1000(
        records,
        full_score,
        recon_errors,
        knn_norm,
    )

    # -----------------------------
    # Summary report
    # -----------------------------
    full_metrics = metrics_df[
        metrics_df["scope"] == "full_population_190306_target"
    ].copy()

    balanced_metrics = metrics_df[
        metrics_df["scope"] == "balanced_25000_per_class"
    ].copy()

    lines = [
        "LightAnomaly v3 — Host-Free Re-Evaluation",
        "=" * 78,
        "Training:",
        "  Existing checkpoint reused; no retraining.",
        "",
        "Evaluation population:",
        f"  Normal                    : {int(np.sum(labels_full == 0)):,}",
        f"  Synthetic anomalies       : {int(np.sum(labels_full == 1)):,}",
        "  Confirmed planet hosts    : 0",
        f"  Total                     : {len(labels_full):,}",
        f"  Base rate                 : {labels_full.mean():.6f}",
        "",
        "Full-population metrics:",
    ]

    for _, r in full_metrics.sort_values("auc_roc", ascending=False).iterrows():
        lines.append(
            f"  {r['algorithm']:<28} "
            f"AUC={r['auc_roc']:.4f}  "
            f"AP={r['average_precision']:.4f}  "
            f"P@100={r.get('precision@100', np.nan):.4f}  "
            f"P@1000={r.get('precision@1000', np.nan):.4f}"
        )

    lines += [
        "",
        "Fair ROC comparison:",
        "  Same balanced sample for all eight algorithms:",
        f"  {BALANCED_NORMALS:,} normal + {BALANCED_ANOMALIES:,} synthetic anomalies.",
    ]

    for _, r in balanced_metrics.sort_values("auc_roc", ascending=False).iterrows():
        lines.append(
            f"  {r['algorithm']:<28} AUC={r['auc_roc']:.4f}"
        )

    lines += [
        "",
        "Synthetic anomaly recovery (Full Pipeline, top 1000):",
    ]

    for _, r in recovery_df.iterrows():
        lines.append(
            f"  {r['anomaly_type']:<18} "
            f"{int(r['found_top1000'])}/{int(r['total'])} "
            f"({r['recovery_percent']:.3f}%)"
        )

    if periodicity:
        lines += [
            "",
            "Downstream Lomb–Scargle verification:",
            f"  Candidate              : {periodicity['filepath']}",
            f"  Rank                   : #{periodicity['rank']}",
            f"  Best period (days)     : {periodicity['best_period_days']:.6f}",
            f"  Best LS power          : {periodicity['best_period_power']:.6f}",
        ]

    lines += [
        "",
        "Artifacts:",
        f"  {OUT_DIR / 'metrics_all.csv'}",
        f"  {OUT_DIR / 'metrics_full_population.csv'}",
        f"  {OUT_DIR / 'metrics_balanced_roc.csv'}",
        f"  {OUT_DIR / 'roc_curves_all_algorithms.png'}",
        f"  {OUT_DIR / 'recovery_by_synthetic_anomaly_type.png'}",
        f"  {OUT_DIR / 'umap_embeddings.png'}",
        f"  {OUT_DIR / 'lomb_scargle_periodogram_top_candidate.png'}",
        f"  {OUT_DIR / 'phase_fold_top_candidate.png'}",
    ]

    (OUT_DIR / "evaluation_summary.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("HOST-FREE RE-EVALUATION COMPLETE")
    print("=" * 78)
    print(f"Evaluation total : {len(records):,}")
    print(f"Normal           : {np.sum(labels_full == 0):,}")
    print(f"Synthetic anomaly: {np.sum(labels_full == 1):,}")
    print("Planet hosts     : 0")

    print("\nFull-population AUC:")
    for _, r in full_metrics.sort_values("auc_roc", ascending=False).iterrows():
        print(f"  {r['algorithm']:<28} {r['auc_roc']:.4f}")

    print("\nArtifacts saved in:")
    print(f"  {OUT_DIR}")

    if len(records) != expected_total:
        print(
            "\n[WARNING] Total is not 190,306. Do NOT update the paper until "
            "the dataset count is confirmed."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
