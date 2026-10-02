"""
=============================================================
compare_algorithms_v3.py — Per-Algorithm Accuracy Comparison
Project: LightAnomaly v3
=============================================================

Evaluates and compares each algorithm independently:

  --- NEURAL NETWORK COMPONENTS ---
  1. CNN Front-End only         (recon error from CNN-only encoder path)
  2. BiLSTM only                (recon error from CNN+BiLSTM encoder path)
  3. Transformer only           (recon error from full encoder, transformer ablated)
  4. Full Encoder Recon Error   (CNN+BiLSTM+Transformer MSE — default)

  --- ANOMALY SCORERS ON EMBEDDINGS ---
  5. KNN Distance               (k-NN in 128-dim embedding space)
  6. Combined (0.8R + 0.2K)    (pipeline default weighted sum)
  7. Isolation Forest           (sklearn, on embeddings)
  8. One-Class SVM              (sklearn, on embeddings, PCA-compressed)
  9. LOF                        (Local Outlier Factor, on embeddings)

  --- RULE-BASED ---
  10. Rule-Based Classifier     (transit/flare/eclipse from classify_anomalies.py)

NOTE on CNN/BiLSTM/Transformer ablations:
  The model is a single end-to-end network. True per-component ablation requires
  re-training or partial forward passes. This script does a PARTIAL FORWARD PASS
  ablation: it cuts the encoder at different depth levels, runs the decoder on that
  partial representation, and measures reconstruction error. This isolates the
  contribution of each stage to the final anomaly signal without retraining.

PREREQUISITES:
  Run anomaly_scoring_v3.py first. Needs:
    Results/anomaly_scores_v3.csv
    Results/all_embeddings_v3.npy
    Results/all_filepaths_v3.npy
    Models/best_model_v3.pt
    Datasets/Anomalies/  and  Datasets/Real_Planets/
  Optional:
    Results/classified_anomalies.csv   (for rule-based accuracy)

OUTPUT:
  Results/algorithm_comparison_v3.csv
  Results/algorithm_comparison_v3.png
  Results/algorithm_comparison_v3.txt

RUN:
  python compare_algorithms_v3.py
=============================================================
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

from model_v3 import HybridAnomalyNet, HybridEncoder, Decoder

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
SCORES_CSV      = "Results/anomaly_scores_v3.csv"
EMBEDDINGS_PATH = "Results/all_embeddings_v3.npy"
FILEPATHS_PATH  = "Results/all_filepaths_v3.npy"
CLASSIFIED_CSV  = "Results/classified_anomalies.csv"   # optional
MODEL_PATH      = "Models/best_model_v3.pt"

ANOMALY_DIR     = "Datasets/Anomalies"
PLANET_DIR      = "Datasets/Real_Planets"
PROCESSED_DIR   = "Datasets/Kepler_Processed"

RESULTS_DIR     = "Results"
OUT_CSV         = "Results/algorithm_comparison_v3.csv"
OUT_PNG         = "Results/algorithm_comparison_v3.png"
OUT_TXT         = "Results/algorithm_comparison_v3.txt"

FIXED_LEN       = 4096
BATCH_SIZE      = 256       # for ablation forward passes
KNN_K           = 10
ISO_CONTAMINATION = 0.01
OCSVM_NU        = 0.01
LOF_K           = 20
ABLATION_N      = 5000      # cap for ablation passes (speed vs accuracy tradeoff)

PREC_K_LIST   = [10, 20, 50, 100, 200, 500, 1000]
RECALL_K_LIST = [100, 500, 1000, 2000, 5000]
# ─────────────────────────────────────────


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def minmax(arr):
    s = MinMaxScaler()
    return s.fit_transform(arr.reshape(-1, 1)).flatten()


def build_labels(filepaths, anomaly_dir, planet_dir=None):
    """Build labels for normal + synthetic anomalies only.

    Confirmed planet-host files are intentionally excluded. If a stale
    filepath list still contains one, it is removed from the evaluation.
    """
    anomaly_files = set(os.listdir(anomaly_dir)) if os.path.exists(anomaly_dir) else set()
    planet_files  = set(os.listdir(planet_dir)) if (planet_dir and os.path.exists(planet_dir)) else set()

    kept_paths, labels, subtypes = [], [], []

    for fp in filepaths:
        fname = os.path.basename(str(fp))

        if fname in planet_files:
            continue

        kept_paths.append(fp)

        if fname in anomaly_files:
            labels.append(1)
            for t in ["micro_transit", "hot_jupiter", "flare", "eclipse", "multi_flare"]:
                if fname.startswith(t):
                    subtypes.append(t)
                    break
            else:
                subtypes.append("synthetic")
        else:
            labels.append(0)
            subtypes.append("normal")

    return np.array(labels), np.array(subtypes), np.array(kept_paths, dtype=object)


def precision_at_k(scores, labels, k):
    top_idx = np.argsort(scores)[::-1][:k]
    return labels[top_idx].sum() / k


def recall_at_k(scores, labels, k):
    top_idx = np.argsort(scores)[::-1][:k]
    total   = labels.sum()
    return (labels[top_idx].sum() / total) if total > 0 else 0.0


def cohens_d(scores, labels):
    normal  = scores[labels == 0]
    anomaly = scores[labels == 1]
    return (anomaly.mean() - normal.mean()) / normal.std() if normal.std() > 0 else 0.0


def evaluate_algorithm(name, scores, labels, n_total):
    scores = np.nan_to_num(scores, nan=0.0)
    auc_roc  = roc_auc_score(labels, scores)
    avg_prec = average_precision_score(labels, scores)
    base_rate = labels.mean()
    lift = avg_prec / base_rate if base_rate > 0 else 0.0
    cd   = cohens_d(scores, labels)
    row  = {
        "Algorithm":     name,
        "AUC-ROC":       round(auc_roc,  4),
        "Avg Precision": round(avg_prec,  4),
        "Lift":          round(lift,      2),
        "Cohens_d":      round(cd,        2),
    }
    for k in PREC_K_LIST:
        row[f"P@{k}"] = round(precision_at_k(scores, labels, k), 4) if k <= n_total else None
    for k in RECALL_K_LIST:
        row[f"R@{k}"] = round(recall_at_k(scores, labels, k), 4)    if k <= n_total else None
    fpr, tpr, _ = roc_curve(labels, scores)
    row["_fpr"] = fpr
    row["_tpr"] = tpr
    return row


# ══════════════════════════════════════════════════════════════
# ABLATION: PARTIAL FORWARD PASSES
# For CNN / BiLSTM / Transformer component isolation
# ══════════════════════════════════════════════════════════════

class CNNOnlyEncoder(nn.Module):
    """Stops after the 4 CNN blocks. Global avg pool + linear to latent."""
    def __init__(self, base: HybridEncoder):
        super().__init__()
        self.cnn_blocks = base.cnn_blocks
        self.to_latent  = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),   # (B, 256, 256) -> (B, 256, 1)
        )
        # Map 256 -> 128 to match decoder input
        self.proj = nn.Linear(256, 128)

    def forward(self, x):
        x = self.cnn_blocks(x)         # (B, 256, 256)
        x = x.mean(dim=2)             # (B, 256)
        return self.proj(x)            # (B, 128)


class CNNBiLSTMEncoder(nn.Module):
    """CNN + BiLSTM only, no Transformer."""
    def __init__(self, base: HybridEncoder):
        super().__init__()
        self.cnn_blocks  = base.cnn_blocks
        self.bilstm      = base.bilstm
        self.lstm_proj   = base.lstm_proj
        self.bottleneck  = base.bottleneck

    def forward(self, x):
        x = self.cnn_blocks(x)         # (B, 256, 256)
        x = x.permute(0, 2, 1)        # (B, 256, 256)
        x, _ = self.bilstm(x)         # (B, 256, 512)
        x = self.lstm_proj(x)         # (B, 256, 256)
        x = x.mean(dim=1)            # (B, 256)
        return self.bottleneck(x)     # (B, 128)


class TransformerOnlyEncoder(nn.Module):
    """
    CNN + Transformer, BiLSTM bypassed.
    Measures the Transformer contribution without sequential context.
    """
    def __init__(self, base: HybridEncoder):
        super().__init__()
        self.cnn_blocks    = base.cnn_blocks
        self.transformer   = base.transformer
        self.pos_embedding = base.pos_embedding
        self.bottleneck    = base.bottleneck

    def forward(self, x):
        x = self.cnn_blocks(x)                          # (B, 256, 256)
        x = x.permute(0, 2, 1)                         # (B, 256, 256)
        seq_len   = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + self.pos_embedding(positions)
        x = self.transformer(x)                         # (B, 256, 256)
        x = x.mean(dim=1)                              # (B, 256)
        return self.bottleneck(x)                       # (B, 128)


def compute_recon_errors(encoder, decoder, fluxes, device, batch_size=BATCH_SIZE):
    """Run partial encoder + decoder, return per-sample MSE."""
    mse_fn = nn.MSELoss(reduction="none")
    errors = []
    n = len(fluxes)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = fluxes[i: i + batch_size]
            x = torch.tensor(
                np.stack(batch)[:, np.newaxis, :],
                dtype=torch.float32
            ).to(device)
            z      = encoder(x)
            x_recon = decoder(z)
            err = mse_fn(x_recon, x).mean(dim=[1, 2])
            errors.append(err.cpu().numpy())
    return np.concatenate(errors)


def load_fluxes_for_ablation(filepaths, max_n=ABLATION_N):
    """
    Load .npy fluxes aligned to filepaths order.
    Caps at max_n to keep ablation fast; uses same indices for all algorithms
    so comparisons are valid.
    """
    search_dirs = [PROCESSED_DIR, ANOMALY_DIR]
    fluxes = []
    for fp in filepaths[:max_n]:
        fname = os.path.basename(str(fp))
        found = False
        for d in search_dirs:
            path = os.path.join(d, fname)
            if os.path.exists(path):
                arr = np.load(path).astype(np.float32)
                if len(arr) != FIXED_LEN:
                    from scipy.interpolate import interp1d
                    x_old = np.linspace(0, 1, len(arr))
                    x_new = np.linspace(0, 1, FIXED_LEN)
                    arr   = interp1d(x_old, arr, kind="linear")(x_new).astype(np.float32)
                fluxes.append(arr)
                found = True
                break
        if not found:
            fluxes.append(np.zeros(FIXED_LEN, dtype=np.float32))
    return fluxes


# ══════════════════════════════════════════════════════════════
# EMBEDDING-BASED SCORERS
# ══════════════════════════════════════════════════════════════

def score_reconstruction_only(scores_df, filepaths):
    recon_map = dict(zip(scores_df["filepath"], scores_df["recon_norm"]))
    return minmax(np.array([recon_map.get(fp, 0.0) for fp in filepaths]))


def score_knn_only(scores_df, filepaths):
    knn_map = dict(zip(scores_df["filepath"], scores_df["knn_norm"]))
    return minmax(np.array([knn_map.get(fp, 0.0) for fp in filepaths]))


def score_combined(scores_df, filepaths):
    score_map = dict(zip(scores_df["filepath"], scores_df["anomaly_score"]))
    return minmax(np.array([score_map.get(fp, 0.0) for fp in filepaths]))


def score_isolation_forest(embeddings):
    print(f"    Fitting Isolation Forest (contamination={ISO_CONTAMINATION})...", flush=True)
    clf = IsolationForest(n_estimators=200, contamination=ISO_CONTAMINATION,
                          random_state=42, n_jobs=-1)
    clf.fit(embeddings)
    return minmax(-clf.decision_function(embeddings))


def score_ocsvm(embeddings):
    n = len(embeddings)
    max_fit = 5000
    print(f"    Fitting One-Class SVM (nu={OCSVM_NU}, fit on {min(n, max_fit):,} samples)...", flush=True)
    rng = np.random.default_rng(42)
    idx = rng.choice(n, size=min(n, max_fit), replace=False)
    pca = PCA(n_components=32, random_state=42)
    fit_pca = pca.fit_transform(embeddings[idx])
    all_pca = pca.transform(embeddings)
    clf = OneClassSVM(kernel="rbf", nu=OCSVM_NU, gamma="scale")
    clf.fit(fit_pca)
    return minmax(-clf.decision_function(all_pca))


def score_lof(embeddings):
    print(f"    Fitting LOF (k={LOF_K}, n={len(embeddings):,})...", flush=True)
    clf = LocalOutlierFactor(n_neighbors=LOF_K, algorithm="ball_tree",
                             n_jobs=-1, novelty=False)
    clf.fit(embeddings)
    return minmax(-clf.negative_outlier_factor_)


def score_rule_based(filepaths):
    if not os.path.exists(CLASSIFIED_CSV):
        return None, f"{CLASSIFIED_CSV} not found — run classify_anomalies.py first"
    df = pd.read_csv(CLASSIFIED_CSV)
    known_types = {"transit", "flare", "eclipse", "multi_flare"}
    clf_map = {row["filepath"]: (1.0 if str(row.get("classified_type","unknown")) in known_types else 0.0)
               for _, row in df.iterrows()}
    return np.array([clf_map.get(fp, 0.0) for fp in filepaths]), None


# ══════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════

def print_table(results, base_rate):
    def sep(n=82): print("─" * n)

    print()
    print("=" * 82)
    print("  ALGORITHM ACCURACY COMPARISON — LightAnomaly v3")
    print("=" * 82)
    print(f"  Base rate : {base_rate:.4f} ({base_rate*100:.2f}% of curves are anomalies)")
    print()

    hdr = f"  {'Algorithm':<30} {'AUC-ROC':>8} {'AP':>8} {'Lift':>7} {'d':>6}  Grade"
    print(hdr); sep()
    for r in results:
        auc = r["AUC-ROC"]
        grade = "EXCELLENT" if auc >= 0.90 else "GOOD" if auc >= 0.80 else "DECENT" if auc >= 0.70 else "FAIR" if auc >= 0.60 else "POOR"
        cd_val = r["Cohens_d"]
        print(f"  {r['Algorithm']:<30} {auc:>8.4f} {r['Avg Precision']:>8.4f} {r['Lift']:>6.1f}x {cd_val:>6.2f}  {grade}")
    sep()

    pk_cols = [c for c in results[0] if c.startswith("P@") and results[0][c] is not None]
    print(f"\n  PRECISION @ K")
    sep()
    print(f"  {'Algorithm':<30}" + "".join(f"{c:>9}" for c in pk_cols))
    sep()
    for r in results:
        vals = "".join(f"{r[c]:>9.4f}" if r[c] is not None else f"{'—':>9}" for c in pk_cols)
        print(f"  {r['Algorithm']:<30}{vals}")
    sep()

    rk_cols = [c for c in results[0] if c.startswith("R@") and results[0][c] is not None]
    print(f"\n  RECALL @ K")
    sep()
    print(f"  {'Algorithm':<30}" + "".join(f"{c:>9}" for c in rk_cols))
    sep()
    for r in results:
        vals = "".join(f"{r[c]:>9.4f}" if r[c] is not None else f"{'—':>9}" for c in rk_cols)
        print(f"  {r['Algorithm']:<30}{vals}")
    sep()

    print(f"\n  BEST PER METRIC")
    sep()
    for metric in ["AUC-ROC", "Avg Precision", "Cohens_d"] + pk_cols[:4]:
        valid = [(r["Algorithm"], r[metric]) for r in results if r.get(metric) is not None]
        if valid:
            best_name, best_val = max(valid, key=lambda x: x[1])
            print(f"  {metric:<20}: {best_name:<32} ({best_val:.4f})")
    sep()
    print()


def save_plot(results, base_rate, out_png):
    alg_names = [r["Algorithm"] for r in results]
    n_alg     = len(alg_names)
    colors    = plt.cm.tab10(np.linspace(0, 1, n_alg))

    fig = plt.figure(figsize=(22, 18))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)

    # ROC overlay
    ax_roc = fig.add_subplot(gs[0, :2])
    for r, c in zip(results, colors):
        fpr, tpr = r.get("_fpr"), r.get("_tpr")
        if fpr is not None:
            ax_roc.plot(fpr, tpr, lw=1.6, color=c,
                        label=f"{r['Algorithm']}  ({r['AUC-ROC']:.4f})")
    ax_roc.plot([0,1],[0,1],"k--",lw=1,label="Random (0.5000)")
    ax_roc.set_title("ROC Curve — All Algorithms", fontweight="bold", fontsize=12)
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(fontsize=7, loc="lower right"); ax_roc.grid(True, alpha=0.3)

    # AUC-ROC bar
    ax_auc = fig.add_subplot(gs[0, 2])
    aucs = [r["AUC-ROC"] for r in results]
    bars = ax_auc.barh(alg_names, aucs, color=colors, edgecolor="k", linewidth=0.4)
    ax_auc.axvline(0.5, color="red", ls="--", lw=1)
    ax_auc.set_xlim(0.4, 1.02); ax_auc.set_title("AUC-ROC", fontweight="bold")
    for bar, val in zip(bars, aucs):
        ax_auc.text(bar.get_width()+0.003, bar.get_y()+bar.get_height()/2,
                    f"{val:.4f}", va="center", fontsize=7)
    ax_auc.grid(True, alpha=0.3, axis="x"); ax_auc.tick_params(labelsize=8)

    # Avg Precision bar
    ax_ap = fig.add_subplot(gs[1, 0])
    aps  = [r["Avg Precision"] for r in results]
    bars = ax_ap.barh(alg_names, aps, color=colors, edgecolor="k", linewidth=0.4)
    ax_ap.axvline(base_rate, color="red", ls="--", lw=1, label=f"Random ({base_rate:.4f})")
    ax_ap.set_title("Average Precision", fontweight="bold")
    for bar, val in zip(bars, aps):
        ax_ap.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
                   f"{val:.4f}", va="center", fontsize=7)
    ax_ap.grid(True, alpha=0.3, axis="x"); ax_ap.tick_params(labelsize=8)

    # Lift bar
    ax_lift = fig.add_subplot(gs[1, 1])
    lifts = [r["Lift"] for r in results]
    bars  = ax_lift.barh(alg_names, lifts, color=colors, edgecolor="k", linewidth=0.4)
    ax_lift.axvline(1.0, color="red", ls="--", lw=1)
    ax_lift.set_title("Lift over Random", fontweight="bold")
    for bar, val in zip(bars, lifts):
        ax_lift.text(bar.get_width()+0.05, bar.get_y()+bar.get_height()/2,
                     f"{val:.1f}x", va="center", fontsize=7)
    ax_lift.grid(True, alpha=0.3, axis="x"); ax_lift.tick_params(labelsize=8)

    # Cohen's d bar
    ax_cd = fig.add_subplot(gs[1, 2])
    cds  = [r["Cohens_d"] for r in results]
    bars = ax_cd.barh(alg_names, cds, color=colors, edgecolor="k", linewidth=0.4)
    ax_cd.axvline(0.5, color="orange", ls="--", lw=1, label="Fair (0.5)")
    ax_cd.axvline(1.0, color="green",  ls="--", lw=1, label="Good (1.0)")
    ax_cd.set_title("Cohen's d (Score Separation)", fontweight="bold")
    for bar, val in zip(bars, cds):
        ax_cd.text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2,
                   f"{val:.2f}", va="center", fontsize=7)
    ax_cd.grid(True, alpha=0.3, axis="x"); ax_cd.tick_params(labelsize=8)

    # Precision@K line plot
    ax_pk  = fig.add_subplot(gs[2, :2])
    pk_cols = [c for c in results[0] if c.startswith("P@") and results[0][c] is not None]
    ks      = [int(c.replace("P@","")) for c in pk_cols]
    for r, c in zip(results, colors):
        vals = [r[col] for col in pk_cols if r[col] is not None]
        ax_pk.plot(ks[:len(vals)], vals, "o-", lw=1.6, color=c,
                   markersize=4, label=r["Algorithm"])
    ax_pk.axhline(base_rate, color="gray", ls="--", lw=1,
                  label=f"Random ({base_rate:.4f})")
    ax_pk.set_xscale("log"); ax_pk.set_title("Precision @ K", fontweight="bold")
    ax_pk.set_xlabel("K"); ax_pk.set_ylabel("Precision")
    ax_pk.legend(fontsize=7, loc="upper right"); ax_pk.grid(True, alpha=0.3)

    # Recall@K line plot
    ax_rk  = fig.add_subplot(gs[2, 2])
    rk_cols = [c for c in results[0] if c.startswith("R@") and results[0][c] is not None]
    rks     = [int(c.replace("R@","")) for c in rk_cols]
    for r, c in zip(results, colors):
        vals = [r[col] for col in rk_cols if r[col] is not None]
        ax_rk.plot(rks[:len(vals)], vals, "o-", lw=1.6, color=c,
                   markersize=4, label=r["Algorithm"])
    ax_rk.set_xscale("log"); ax_rk.set_title("Recall @ K", fontweight="bold")
    ax_rk.set_xlabel("K"); ax_rk.set_ylabel("Recall")
    ax_rk.legend(fontsize=7); ax_rk.grid(True, alpha=0.3)

    fig.suptitle("LightAnomaly v3 — Algorithm Accuracy Comparison",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot  saved → {out_png}")


def save_csv(results, out_csv):
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"  CSV   saved → {out_csv}")


def save_txt(results, base_rate, out_txt):
    lines = [
        "LightAnomaly v3 — Algorithm Accuracy Comparison",
        "=" * 62,
        f"Base rate: {base_rate:.4f}  ({base_rate*100:.2f}% anomalies)", "",
    ]
    for r in results:
        cd_val = r["Cohens_d"]
        lines += [
            "─" * 62,
            f"Algorithm      : {r['Algorithm']}",
            f"  AUC-ROC      : {r['AUC-ROC']:.4f}",
            f"  Avg Precision: {r['Avg Precision']:.4f}",
            f"  Lift         : {r['Lift']:.1f}x",
            f"  Cohen's d    : {cd_val:.2f}",
        ]
        for c in [k for k in r if k.startswith("P@") and r[k] is not None]:
            lines.append(f"  {c:<14} : {r[c]:.4f}")
        for c in [k for k in r if k.startswith("R@") and r[k] is not None]:
            lines.append(f"  {c:<14} : {r[c]:.4f}")
    lines += ["─" * 62, "", "BEST PER METRIC", "─" * 62]
    for metric in ["AUC-ROC", "Avg Precision", "Cohens_d"]:
        valid = [(r["Algorithm"], r[metric]) for r in results if r.get(metric) is not None]
        if valid:
            best_name, best_val = max(valid, key=lambda x: x[1])
            label = "Cohen's d" if metric == "Cohens_d" else metric
            lines.append(f"  {label:<20}: {best_name}  ({best_val:.4f})")
    with open(out_txt, "w") as f:
        f.write("\n".join(lines))
    print(f"  TXT   saved → {out_txt}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print(f"\n{'='*62}")
    print(f"  ALGORITHM ACCURACY COMPARISON — LightAnomaly v3")
    print(f"{'='*62}\n")

    # ── Check prerequisites ───────────────────────────────────
    for path in [SCORES_CSV, EMBEDDINGS_PATH, FILEPATHS_PATH]:
        if not os.path.exists(path):
            print(f"[ERROR] Missing: {path}")
            print("  Run anomaly_scoring_v3.py first.")
            sys.exit(1)

    scores_df  = pd.read_csv(SCORES_CSV)
    embeddings = np.load(EMBEDDINGS_PATH)
    filepaths  = np.load(FILEPATHS_PATH, allow_pickle=True)

    print(f"  Scores CSV   : {len(scores_df):,} rows")
    print(f"  Embeddings   : {embeddings.shape}")
    print(f"  Filepaths    : {len(filepaths):,}")

    labels, subtypes, kept_filepaths = build_labels(filepaths, ANOMALY_DIR, PLANET_DIR)

    # Defensive alignment for stale artifacts: the current anomaly scorer
    # writes no Real_Planets rows, so this normally keeps every row.
    kept_set = set(map(lambda x: os.path.basename(str(x)), kept_filepaths))
    keep_mask = np.array([os.path.basename(str(fp)) in kept_set for fp in filepaths], dtype=bool)
    embeddings = embeddings[keep_mask]
    scores_df = scores_df.iloc[np.flatnonzero(keep_mask)].reset_index(drop=True)
    filepaths = filepaths[keep_mask]
    n_total   = len(labels)
    n_anom    = int(labels.sum())
    base_rate = n_anom / n_total

    print(f"  Synthetic anomalies: {n_anom:,}  /  Total: {n_total:,}  /  Base rate: {base_rate:.4f}")

    if n_anom == 0:
        print("\n[ERROR] No anomaly labels found.")
        sys.exit(1)

    # ── Load model for ablation passes ───────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device       : {device}\n")

    model_loaded = False
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        full_model = HybridAnomalyNet().to(device)
        full_model.load_state_dict(checkpoint["model_state"])
        full_model.eval()
        model_loaded = True
        print(f"  Model loaded : epoch {checkpoint['epoch']}, "
              f"val_loss={checkpoint['val_loss']:.6f}")
    else:
        print(f"  [WARN] {MODEL_PATH} not found — CNN/BiLSTM/Transformer ablations skipped.")

    algorithms = []

    def run(name, score_fn, *args):
        t0 = time.time()
        print(f"\n  [{name}]")
        try:
            result = score_fn(*args)
            # score_rule_based returns (scores, err)
            if isinstance(result, tuple):
                scores, err = result
                if err:
                    print(f"    Skipped: {err}")
                    return
            else:
                scores = result
            if scores is None:
                return
            r = evaluate_algorithm(name, scores, labels, n_total)
            algorithms.append(r)
            print(f"    AUC-ROC={r['AUC-ROC']:.4f}  AP={r['Avg Precision']:.4f}  "
                  f"d={r['Cohens_d']:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            import traceback
            print(f"    ERROR: {e}")
            traceback.print_exc()

    # ── Ablation: CNN only ────────────────────────────────────
    if model_loaded:
        print(f"\n  Loading {min(ABLATION_N, n_total):,} fluxes for ablation passes "
              f"(cap={ABLATION_N})...")
        fluxes_sub = load_fluxes_for_ablation(filepaths, max_n=ABLATION_N)
        labels_sub = labels[:ABLATION_N]
        n_sub      = len(labels_sub)
        print(f"  Loaded {n_sub:,} fluxes  (anomalies: {labels_sub.sum()})")

        base_encoder = full_model.encoder
        decoder      = full_model.decoder

        def ablation_score(enc_class, enc_kwargs=None):
            partial_enc = enc_class(base_encoder).to(device).eval()
            errors = compute_recon_errors(partial_enc, decoder, fluxes_sub, device)
            scores_full = np.zeros(n_total)
            scores_full[:n_sub] = minmax(errors)
            # Points not scored get median (neutral) — avoids dragging AUC
            scores_full[n_sub:] = scores_full[:n_sub].mean()
            return minmax(scores_full)

        print(f"\n  [CNN Front-End only]")
        t0 = time.time()
        try:
            partial_enc = CNNOnlyEncoder(base_encoder).to(device).eval()
            errors = compute_recon_errors(partial_enc, decoder, fluxes_sub, device)
            scores_full = np.full(n_total, np.mean(minmax(errors)))
            scores_full[:n_sub] = minmax(errors)
            r = evaluate_algorithm("CNN Front-End only", minmax(scores_full), labels, n_total)
            algorithms.append(r)
            print(f"    AUC-ROC={r['AUC-ROC']:.4f}  AP={r['Avg Precision']:.4f}  "
                  f"d={r['Cohens_d']:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"    ERROR: {e}")

        print(f"\n  [CNN + BiLSTM (no Transformer)]")
        t0 = time.time()
        try:
            partial_enc = CNNBiLSTMEncoder(base_encoder).to(device).eval()
            errors = compute_recon_errors(partial_enc, decoder, fluxes_sub, device)
            scores_full = np.full(n_total, np.mean(minmax(errors)))
            scores_full[:n_sub] = minmax(errors)
            r = evaluate_algorithm("CNN + BiLSTM (no Transformer)", minmax(scores_full), labels, n_total)
            algorithms.append(r)
            print(f"    AUC-ROC={r['AUC-ROC']:.4f}  AP={r['Avg Precision']:.4f}  "
                  f"d={r['Cohens_d']:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"    ERROR: {e}")

        print(f"\n  [CNN + Transformer (no BiLSTM)]")
        t0 = time.time()
        try:
            partial_enc = TransformerOnlyEncoder(base_encoder).to(device).eval()
            errors = compute_recon_errors(partial_enc, decoder, fluxes_sub, device)
            scores_full = np.full(n_total, np.mean(minmax(errors)))
            scores_full[:n_sub] = minmax(errors)
            r = evaluate_algorithm("CNN + Transformer (no BiLSTM)", minmax(scores_full), labels, n_total)
            algorithms.append(r)
            print(f"    AUC-ROC={r['AUC-ROC']:.4f}  AP={r['Avg Precision']:.4f}  "
                  f"d={r['Cohens_d']:.2f}  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"    ERROR: {e}")

    # ── Full pipeline algorithms ──────────────────────────────
    run("Reconstruction Error (full)",   score_reconstruction_only, scores_df, filepaths)
    run("KNN Distance",                  score_knn_only,            scores_df, filepaths)
    run("Combined (0.8R + 0.2K)",        score_combined,            scores_df, filepaths)
    run("Isolation Forest",              score_isolation_forest,    embeddings)

    if n_total <= 50_000:
        run("One-Class SVM",             score_ocsvm,               embeddings)
    else:
        print(f"\n  [One-Class SVM] — skipped (n={n_total:,} > 50,000; too slow)")

    run("LOF",                           score_lof,                 embeddings)
    run("Rule-Based Classifier",         score_rule_based,          filepaths)

    if not algorithms:
        print("\n[ERROR] No algorithms produced results.")
        sys.exit(1)

    # ── Print and save ────────────────────────────────────────
    print_table(algorithms, base_rate)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_csv(algorithms, OUT_CSV)
    save_plot(algorithms, base_rate, OUT_PNG)
    save_txt(algorithms, base_rate, OUT_TXT)

    best_auc = max(algorithms, key=lambda r: r["AUC-ROC"])
    best_ap  = max(algorithms, key=lambda r: r["Avg Precision"])

    print(f"\n{'='*62}")
    print(f"  DONE")
    print(f"{'='*62}")
    print(f"  Best AUC-ROC       : {best_auc['Algorithm']}  ({best_auc['AUC-ROC']:.4f})")
    print(f"  Best Avg Precision : {best_ap['Algorithm']}  ({best_ap['Avg Precision']:.4f})")
    print(f"\n  {OUT_CSV}")
    print(f"  {OUT_PNG}")
    print(f"  {OUT_TXT}")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()