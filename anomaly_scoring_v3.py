"""
=============================================================
anomaly_scoring_v3.py — Anomaly Scoring for LightAnomaly v3
Project: LightAnomaly v3 — Hybrid CNN+BiLSTM+Transformer Anomaly Detection
=============================================================

This is a copy of anomaly_scoring.py with the following changes:
- Import HybridAnomalyNet from model_v3 instead of ContrastiveAutoencoder from model
- Load model from Models/best_model_v3.pt
- Instantiate as model = HybridAnomalyNet().to(device)
- Apply the shape-safe batch fix from Fix 2 in encode_and_reconstruct
- Change output paths: Results/anomaly_scores_v3.csv, Results/all_embeddings_v3.npy, Results/all_filepaths_v3.npy
- Change the header print to say "ANOMALY SCORING v3"
- Everything else (KNN scoring, MinMax normalization, CSV saving) is identical
=============================================================
"""

import os
import csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

from model_v3 import HybridAnomalyNet, mse_loss

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
PROCESSED_DIR  = "Datasets/Kepler_Processed"
ANOMALY_DIR    = "Datasets/Anomalies"
MODEL_PATH     = "Models/best_model_v3.pt"
RESULTS_DIR    = "Results"
PLOT_DIR       = "Datasets/Plots"

LATENT_DIM     = 128
PROJ_DIM       = 64
BATCH_SIZE     = 512        # larger batch = faster GPU inference
TOP_K          = 100        # evaluate top 100
FIXED_LEN      = 4096

# Scoring weights — reconstruction dominates
RECON_WEIGHT   = 0.80
KNN_WEIGHT     = 0.20

# KNN settings
KNN_K          = 10         # number of neighbors

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,    exist_ok=True)
# ─────────────────────────────────────────


def load_all_curves(processed_dir, anomaly_dir):
    """Load normal Kepler curves and synthetic anomalies only.

    Confirmed planets in Datasets/Real_Planets are completely excluded.
    """
    fluxes, filepaths, true_labels = [], [], []

    # 1. Kepler_Processed — normal stars (label 0)
    for f in sorted(os.listdir(processed_dir)):
        if f.endswith(".npy"):
            fluxes.append(np.load(os.path.join(processed_dir, f)))
            filepaths.append(f)
            true_labels.append(0)

    # 2. Anomalies — synthetic (label 1)
    for f in sorted(os.listdir(anomaly_dir)):
        if f.endswith(".npy"):
            fluxes.append(np.load(os.path.join(anomaly_dir, f)))
            filepaths.append(f)
            true_labels.append(1)

    return fluxes, filepaths, true_labels


def encode_and_reconstruct(model, fluxes, device, batch_size=512):
    """Encode all fluxes and compute reconstructions with shape safety."""
    model.eval()
    embeddings      = []
    recon_errors    = []
    reconstructions = []
    mse_fn = nn.MSELoss(reduction="none")
    n      = len(fluxes)

    print(f"  Encoding {n:,} curves in batches of {batch_size}...", flush=True)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = fluxes[i : i + batch_size]
            safe_batch = []
            for arr in batch:
                if len(arr) != FIXED_LEN:
                    from scipy.interpolate import interp1d
                    x_old = np.linspace(0, 1, len(arr))
                    x_new = np.linspace(0, 1, FIXED_LEN)
                    arr = interp1d(x_old, arr, kind="linear")(x_new).astype(np.float32)
                safe_batch.append(arr)
            x = torch.tensor(
                np.stack(safe_batch)[:, np.newaxis, :],
                dtype=torch.float32
            ).to(device)

            z, x_recon, _ = model(x)
            err = mse_fn(x_recon, x).mean(dim=[1, 2])

            embeddings.append(z.cpu().numpy())
            recon_errors.append(err.cpu().numpy())
            for r in x_recon.cpu().numpy():
                reconstructions.append(r[0])

            if (i // batch_size) % 100 == 0:
                pct = min(100.0, i / n * 100)
                print(f"    {pct:5.1f}%  ({i:,}/{n:,})", flush=True)

    embeddings   = np.vstack(embeddings)
    recon_errors = np.concatenate(recon_errors)
    print(f"    100.0%  ({n:,}/{n:,})", flush=True)
    return embeddings, recon_errors, reconstructions


def compute_knn_scores(embeddings, k=KNN_K):
    """KNN anomaly score using sklearn NearestNeighbors."""
    print(f"  [KNN] Building index  n={len(embeddings):,}  d={embeddings.shape[1]}  k={k} ...", flush=True)
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree", n_jobs=-1)
    nbrs.fit(embeddings)
    distances, _ = nbrs.kneighbors(embeddings)
    # Exclude self (column 0 is distance 0)
    knn_scores = distances[:, 1:].mean(axis=1)
    return knn_scores


def robust_minmax(arr):
    """Pure MinMax normalization to [0, 1]."""
    scaler = MinMaxScaler()
    return scaler.fit_transform(arr.reshape(-1, 1)).flatten()


def compute_anomaly_scores(recon_errors, embeddings):
    """
    Combine reconstruction error + KNN distance into final [0,1] score.

    Order matters (Fix 4): KNN must be computed BEFORE combined score.
    """
    # Step 1: KNN scores (Fix 4 — must be first)
    knn_raw = compute_knn_scores(embeddings)

    # Step 2: Pure MinMax normalization (Fix 3)
    recon_norm = robust_minmax(recon_errors)
    knn_norm   = robust_minmax(knn_raw)

    # Step 3: Weighted combination (Fix 2)
    combined = RECON_WEIGHT * recon_norm + KNN_WEIGHT * knn_norm

    # Step 4: Final MinMax to guarantee [0, 1]
    final = robust_minmax(combined)

    return final, knn_raw, recon_norm, knn_norm


def evaluate(anomaly_scores, true_labels):
    """Precision@K and ROC-AUC evaluation."""
    ranked_idx = np.argsort(anomaly_scores)[::-1]

    print(f"\n  {'─'*55}")
    print(f"  PRECISION AT MULTIPLE K")
    print(f"  {'─'*55}")

    from sklearn.metrics import roc_auc_score

    best_precision, best_k = 0, 0

    for k in [20, 50, 100, 200, 500, 1000]:
        top_k_labels = [true_labels[i] for i in ranked_idx[:k]]
        p   = sum(top_k_labels) / k
        bar = "█" * int(p * 40)
        print(f"  Precision@{k:<5}: {p:.4f}  {bar} ({sum(top_k_labels)} anomalies)")
        if p > best_precision:
            best_precision, best_k = p, k

    try:
        auc = roc_auc_score(true_labels, anomaly_scores)
    except Exception:
        auc = float("nan")

    print(f"\n  ROC-AUC        : {auc:.4f}")
    print(f"  Best Precision : {best_precision:.4f}  @K={best_k}")
    print(f"  {'─'*55}")
    return auc, ranked_idx


def plot_residuals(flux_orig, flux_recon, filename, rank, score, true_label, save_dir):
    """Per-timestep residual plot for top-K anomalies (Fix 8)."""
    residual = np.abs(flux_orig - flux_recon)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9))

    # Extract KIC ID from filename
    kic_id = filename.replace(".npy", "").replace("KIC_", "")
    if kic_id.isdigit():
        title_name = f"KIC {int(kic_id):07d}"
    else:
        title_name = filename[:25]

    fig.suptitle(
        f"{title_name}  |  Score: {score:.4f}  |  Rank #{rank}  |  "
        f"{'TRUE ANOMALY' if true_label == 1 else 'NORMAL STAR'}",
        fontsize=11, fontweight="bold"
    )

    # Panel 1: Original
    axes[0].plot(flux_orig, color="steelblue", linewidth=0.6)
    axes[0].set_title("Original Light Curve")
    axes[0].set_ylabel("Normalized Flux")
    axes[0].axhline(0, color="gray", linewidth=0.4, linestyle="--")

    # Panel 2: Reconstruction
    axes[1].plot(flux_orig,  color="steelblue",   linewidth=0.5, alpha=0.5, label="Original")
    axes[1].plot(flux_recon, color="darkorange",   linewidth=0.7, label="Reconstruction")
    axes[1].set_title("Model Reconstruction vs Original")
    axes[1].set_ylabel("Normalized Flux")
    axes[1].legend(fontsize=9)

    # Panel 3: Residual
    axes[2].plot(residual, color="crimson", linewidth=0.7, label="|Original − Reconstruction|")
    axes[2].set_title("Absolute Residual — WHERE the anomaly occurs")
    axes[2].set_ylabel("|Residual|")
    axes[2].set_xlabel("Timestep (0–4095)")
    axes[2].legend(fontsize=9)

    plt.tight_layout()
    safe_name = filename.replace(".npy", "").replace("/", "_")[:50]
    path = os.path.join(save_dir, f"rank_{rank:04d}_{safe_name}.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    return path


def plot_score_distribution(anomaly_scores, true_labels, save_path):
    """Distribution plot of scores."""
    labels_arr      = np.array(true_labels)
    normal_scores   = anomaly_scores[labels_arr == 0]
    anomaly_scores_ = anomaly_scores[labels_arr == 1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(normal_scores,   bins=100, alpha=0.6, color="steelblue",
                 label="Normal stars",       density=True)
    axes[0].hist(anomaly_scores_, bins=100, alpha=0.6, color="crimson",
                 label="Anomalies/Planets", density=True)
    axes[0].set_xlabel("Anomaly Score")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Score Distribution: Normal vs Anomaly/Planet")
    axes[0].legend()
    axes[0].set_xlim(0, 1)

    # Zoomed view — top 1%
    threshold_99 = np.percentile(anomaly_scores, 99)
    axes[1].hist(normal_scores[normal_scores > threshold_99],
                 bins=50, alpha=0.6, color="steelblue",
                 label="Normal (top 1%)", density=True)
    axes[1].hist(anomaly_scores_[anomaly_scores_ > threshold_99],
                 bins=50, alpha=0.6, color="crimson",
                 label="Anomaly (top 1%)", density=True)
    axes[1].set_xlabel("Anomaly Score")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Score Distribution — Top 1% Only")
    axes[1].legend()

    plt.suptitle("LightAnomaly v3 — Score Separation Analysis", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  ANOMALY SCORING v3 — PURE MINMAX + KNN + EMBEDDINGS")
    print(f"{'='*60}")
    print(f"  Device         : {device}")
    print(f"  Recon weight   : {RECON_WEIGHT}")
    print(f"  KNN weight     : {KNN_WEIGHT}  (k={KNN_K})")
    print(f"  Batch size     : {BATCH_SIZE}")
    print(f"  TOP_K          : {TOP_K}")
    print(f"  Evaluation scope: NORMAL + SYNTHETIC ANOMALIES ONLY")
    print(f"  Confirmed planets: EXCLUDED")
    print(f"  Normalization  : Pure MinMax (no clipping, no z-score)")
    print(f"{'='*60}\n")

    # ── Load model ─────────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] No model found at {MODEL_PATH}. Run train_v3.py first.")
        return

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = HybridAnomalyNet().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  Model loaded — epoch {checkpoint['epoch']}, val_loss={checkpoint['val_loss']:.6f}\n")

    # ── Load curves ────────────────────────────────────────────────────────
    print("  Loading normal Kepler + synthetic anomalies (confirmed planets excluded)...")
    fluxes, filepaths, true_labels = load_all_curves(PROCESSED_DIR, ANOMALY_DIR)
    labels_arr = np.array(true_labels)
    n_normal   = int((labels_arr == 0).sum())
    n_anom     = int((labels_arr == 1).sum())
    print(f"  Normal (Kepler_Processed) : {n_normal:,}")
    print(f"  Synthetic anomalies : {n_anom:,}")
    print(f"  Total                     : {len(fluxes):,}\n")

    # ── Encode ─────────────────────────────────────────────────────────────
    embeddings, recon_errors, reconstructions = encode_and_reconstruct(
        model, fluxes, device, BATCH_SIZE
    )

    # Diagnostic stats
    re_normal = recon_errors[labels_arr == 0]
    re_anom   = recon_errors[labels_arr == 1]
    print(f"\n  Recon error — normal   mean: {re_normal.mean():.4f}  p99={np.percentile(re_normal, 99):.4f}  max={re_normal.max():.4f}")
    print(f"  Recon error — anomaly  mean: {re_anom.mean():.4f}  p99={np.percentile(re_anom, 99):.4f}  max={re_anom.max():.4f}")
    print(f"  Separation ratio (mean)     : {re_anom.mean() / max(re_normal.mean(), 1e-9):.2f}x")

    # ── Score ──────────────────────────────────────────────────────────────
    print("\n  Computing anomaly scores (Fix 4: KNN first)...")
    final_scores, knn_raw, recon_norm, knn_norm = compute_anomaly_scores(recon_errors, embeddings)

    print(f"\n  Final score stats:")
    print(f"    min={final_scores.min():.4f}  max={final_scores.max():.4f}  mean={final_scores.mean():.4f}  p99={np.percentile(final_scores, 99):.4f}")

    # ── Evaluate ───────────────────────────────────────────────────────────
    auc, ranked_idx = evaluate(final_scores, true_labels)

    # ── Save embeddings (Fix 6) ────────────────────────────────────────────
    emb_path = os.path.join(RESULTS_DIR, "all_embeddings_v3.npy")
    fp_path  = os.path.join(RESULTS_DIR, "all_filepaths_v3.npy")
    np.save(emb_path, embeddings)
    np.save(fp_path, np.array(filepaths, dtype=object))
    print(f"\n  Embeddings saved → {emb_path}  (shape: {embeddings.shape})")
    print(f"  Filepaths saved → {fp_path}")

    # ── Save CSV (Fix 7) ───────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "anomaly_scores_v3.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filepath", "recon_error", "knn_distance",
            "recon_norm", "knn_norm", "anomaly_score", "rank"
        ])
        for rank_i, idx in enumerate(ranked_idx, 1):
            writer.writerow([
                filepaths[idx],
                round(float(recon_errors[idx]),  6),
                round(float(knn_raw[idx]),       6),
                round(float(recon_norm[idx]),    6),
                round(float(knn_norm[idx]),      6),
                round(float(final_scores[idx]),  6),
                rank_i
            ])
    print(f"  Ranked CSV      → {csv_path}")

    # ── Distribution plot ──────────────────────────────────────────────────
    dist_path = os.path.join(RESULTS_DIR, "score_distribution_v3.png")
    plot_score_distribution(final_scores, true_labels, dist_path)
    print(f"  Score dist plot → {dist_path}")

    # ── Interpretability plots for top-K (Fix 8) ───────────────────────────
    print(f"\n  Generating residual plots for top {TOP_K}...")
    for rank_i, idx in enumerate(ranked_idx[:TOP_K], 1):
        plot_residuals(
            fluxes[idx], reconstructions[idx],
            filepaths[idx], rank_i,
            final_scores[idx], true_labels[idx],
            PLOT_DIR
        )

    # ── Summary breakdown ─────────────────────────────────────────────────
    top_k_files = [filepaths[i] for i in ranked_idx[:TOP_K]]
    top_k_labels = [true_labels[i] for i in ranked_idx[:TOP_K]]

    # Count by type from filename patterns (mutually exclusive via elif)
    transits, flares, eclipses, micro, normals = 0, 0, 0, 0, 0
    for f, lbl in zip(top_k_files, top_k_labels):
        fl = f.lower()
        if "transit" in fl or "jupiter" in fl:
            transits += 1
        elif "flare" in fl:
            flares += 1
        elif "eclipse" in fl:
            eclipses += 1
        elif "micro" in fl:
            micro += 1
        else:
            normals += 1

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  ROC-AUC              : {auc:.4f}")
    print(f"\n  Top {TOP_K} breakdown:")
    print(f"    True anomalies     : {transits + flares + eclipses + micro}")
    print(f"      Transits/HotJup  : {transits}")
    print(f"      Flares           : {flares}")
    print(f"      Eclipses         : {eclipses}")
    print(f"      Micro-transits   : {micro}")
    print(f"    Confirmed planets  : EXCLUDED")
    print(f"    Normal stars (FP)  : {normals}  (investigate these)")
    print(f"\n  Files saved to:")
    print(f"    Results/anomaly_scores_v3.csv")
    print(f"    Results/all_embeddings_v3.npy  (shape: {embeddings.shape})")
    print(f"    Results/all_filepaths_v3.npy")
    print(f"    Results/score_distribution_v3.png")
    print(f"    Datasets/Plots/rank_*.png  (top {TOP_K} residual plots)")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()