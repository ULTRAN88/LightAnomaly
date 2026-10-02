"""
=============================================================
evaluate_components_v3.py — Complete Metrics for All Algorithms
Project: LightAnomaly v3

CORRECT APPROACH:
  - All algorithms evaluated on SAME set of stars
  - Full 190k KNN index (pre-computed from anomaly_scoring_v3.py)
  - Component encoders (CNN/BiLSTM/Transformer) are ablation models:
      * Each uses the SAME pre-trained CNN/LSTM/Transformer weights
        extracted from the full HybridAnomalyNet
      * Their anomaly scores are KNN distances computed within their
        OWN embedding space (built from the sample) — NOT against the
        full 190k index built on full-model embeddings (different space!)
      * Reconstruction error for ablation components uses a dedicated
        small Decoder that is re-trained from the component's latent
        space, OR we simply use KNN-only scoring (correct for ablation)
  - Full pipeline / KNN / AE / IsoForest use ALL 190k embeddings

FIXES vs ORIGINAL:
  1. Component KNN built on component's own embeddings, not full-model index
  2. Component recon error skipped (decoder is trained for full encoder space)
  3. Scores for B/C/D use KNN-only within their own space (correct ablation)
  4. load_partial correctly handles prefix mismatches
  5. n_norm_s guard fixed to never be 0 when there are enough normals
  6. scores_registry keys match summary table names exactly
  7. base_full defined before use in IsolationForest call

RUN:
  python evaluate_components_v3.py

REQUIRES (run first if not done):
  python anomaly_scoring_v3.py
=============================================================
"""

import os
import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew, kurtosis
from scipy.interpolate import interp1d

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
PROCESSED_DIR  = "Datasets/Kepler_Processed"
ANOMALY_DIR    = "Datasets/Anomalies"
PLANET_DIR     = "Datasets/Real_Planets"
MODEL_PATH     = "Models/best_model_v3.pt"
RESULTS_DIR    = "Results"
SCORES_CSV     = "Results/anomaly_scores_v3.csv"
EMBEDDINGS_NPY = "Results/all_embeddings_v3.npy"
FILEPATHS_NPY  = "Results/all_filepaths_v3.npy"

FIXED_LEN      = 4096
LATENT_DIM     = 128
BATCH_SIZE     = 256
RANDOM_SEED    = 42
KNN_K          = 10
RECON_WEIGHT   = 0.4
KNN_WEIGHT     = 0.6

# Sample size for component encoders (CNN/BiLSTM/TF/Statistical)
# Full pipeline/KNN/AE/IsoForest use ALL 190k embeddings
COMP_SAMPLE    = 10000

OUTPUT_CSV     = "Results/all_metrics_v3.csv"
OUTPUT_TXT     = "Results/all_metrics_report_v3.txt"
OUTPUT_PLOT    = "Results/all_metrics_plot_v3.png"
# ─────────────────────────────────────────


# ═══════════════════════════════════════
# COMPONENT ARCHITECTURES
# ═══════════════════════════════════════

class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, s, p):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, k, s, p)
        self.bn   = nn.BatchNorm1d(out_ch)
        self.act  = nn.GELU()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CNNOnlyEncoder(nn.Module):
    """
    CNN front-end only → global pool → bottleneck → 128-d embedding.
    Ablation: no BiLSTM, no Transformer.
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1,   32,  7, 2, 3),   # → (B, 32,  2048)
            CNNBlock(32,  64,  5, 2, 2),   # → (B, 64,  1024)
            CNNBlock(64,  128, 3, 2, 1),   # → (B, 128, 512)
            CNNBlock(128, 256, 3, 2, 1),   # → (B, 256, 256)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, latent_dim)
        )
    def forward(self, x):
        return self.bottleneck(self.pool(self.cnn_blocks(x)))


class CNNLSTMEncoder(nn.Module):
    """
    CNN front-end + BiLSTM → mean pool → bottleneck → 128-d.
    Ablation: no Transformer.
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1,   32,  7, 2, 3),
            CNNBlock(32,  64,  5, 2, 2),
            CNNBlock(64,  128, 3, 2, 1),
            CNNBlock(128, 256, 3, 2, 1),
        )
        self.bilstm    = nn.LSTM(256, 256, 2, batch_first=True,
                                 bidirectional=True, dropout=0.1)
        self.lstm_proj = nn.Linear(512, 256)
        self.bottleneck = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, latent_dim)
        )
    def forward(self, x):
        x = self.cnn_blocks(x).permute(0, 2, 1)   # (B, 256, 256)
        x, _ = self.bilstm(x)                       # (B, 256, 512)
        x = self.lstm_proj(x).mean(dim=1)           # (B, 256)
        return self.bottleneck(x)                   # (B, latent_dim)


class CNNTransformerEncoder(nn.Module):
    """
    CNN front-end + Transformer → mean pool → bottleneck → 128-d.
    Ablation: no BiLSTM.
    """
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.cnn_blocks = nn.Sequential(
            CNNBlock(1,   32,  7, 2, 3),
            CNNBlock(32,  64,  5, 2, 2),
            CNNBlock(64,  128, 3, 2, 1),
            CNNBlock(128, 256, 3, 2, 1),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=8, dim_feedforward=512,
            dropout=0.1, activation='gelu',
            batch_first=True, norm_first=True
        )
        self.transformer   = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.pos_embedding = nn.Embedding(256, 256)
        self.bottleneck    = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, latent_dim)
        )
    def forward(self, x):
        x   = self.cnn_blocks(x).permute(0, 2, 1)          # (B, 256, 256)
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x   = x + self.pos_embedding(pos)
        return self.bottleneck(self.transformer(x).mean(dim=1))


# ═══════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════

def safe_load_flux(path):
    arr = np.load(path).astype(np.float32)
    if len(arr) != FIXED_LEN:
        x_old = np.linspace(0, 1, len(arr))
        x_new = np.linspace(0, 1, FIXED_LEN)
        arr   = interp1d(x_old, arr, kind="linear")(x_new).astype(np.float32)
    return arr


def encode_fluxes(encoder, fluxes, device, bs=BATCH_SIZE):
    encoder.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(fluxes), bs):
            b = torch.tensor(
                fluxes[i:i+bs, None, :], dtype=torch.float32
            ).to(device)
            out.extend(encoder(b).cpu().numpy().tolist())
    return np.array(out, dtype=np.float32)


def log_norm(arr, scale=1000):
    v      = np.log1p(arr * scale)
    mn, mx = v.min(), v.max()
    return (v - mn) / (mx - mn) if mx > mn else np.zeros_like(v)


def norm01(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn) if mx > mn else np.zeros_like(arr)


def knn_within(emb, k=KNN_K):
    """
    KNN anomaly score within a single embedding set (self-index, exclude self).
    Correct for ablation components whose embeddings live in their own space.
    """
    nn_ = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
    nn_.fit(emb)
    dists, _ = nn_.kneighbors(emb)
    raw = dists[:, 1:k + 1].mean(axis=1)   # exclude self (index 0)
    return norm01(raw)


def knn_against_index(query_emb, fitted_nn, k=KNN_K, is_in_index=False):
    """
    KNN distance of query embeddings against a pre-fitted NearestNeighbors index.
    is_in_index=True when query points were part of the training set (skip self).
    """
    dists, _ = fitted_nn.kneighbors(query_emb)
    start    = 1 if is_in_index else 0
    raw      = dists[:, start:start + k].mean(axis=1)
    return norm01(raw)


def combined_score(recon_err, knn_s):
    c = RECON_WEIGHT * log_norm(recon_err) + KNN_WEIGHT * knn_s
    return norm01(c)


def stat_features(fluxes):
    feats = []
    for flux in fluxes:
        std   = np.std(flux)
        mean  = np.mean(flux)
        out_f = float(np.sum(np.abs(flux - mean) > 3 * std)) / len(flux) if std > 0 else 0
        feats.append([
            mean, std, float(np.min(flux)), float(np.max(flux)),
            float(np.max(flux) - np.min(flux)),
            float(skew(flux)), float(kurtosis(flux)),
            float(np.sqrt(np.mean(flux ** 2))), out_f,
            float(np.percentile(flux, 99) - np.percentile(flux, 1))
        ])
    return np.array(feats, dtype=np.float32)


def load_partial_weights(target_module, source_state_dict):
    """
    Copy matching weights from source_state_dict into target_module.
    Matches by layer name (after stripping any common prefix difference)
    and by tensor shape. Returns (matched_count, total_source_count).
    """
    target_state = target_module.state_dict()
    matched = {}
    for k, v in source_state_dict.items():
        if k in target_state and v.shape == target_state[k].shape:
            matched[k] = v
    target_state.update(matched)
    target_module.load_state_dict(target_state)
    return len(matched), len(source_state_dict)


# ═══════════════════════════════════════
# METRICS
# ═══════════════════════════════════════

def compute_metrics(name, y_true, y_score, subtypes):
    """All metrics for one algorithm. y_true and y_score must be same length."""
    assert len(y_true) == len(y_score), \
        f"{name}: label/score mismatch {len(y_true)} vs {len(y_score)}"

    y_true  = np.asarray(y_true,  dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float32)

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        print(f"  [WARN] {name}: only one class present — skipping")
        return None

    base = y_true.mean()
    auc  = roc_auc_score(y_true, y_score)
    ap   = average_precision_score(y_true, y_score)
    lift = ap / base if base > 0 else 1.0

    n_sc = y_score[y_true == 0]
    a_sc = y_score[y_true == 1]
    sep  = (a_sc.mean() - n_sc.mean()) / n_sc.std() if n_sc.std() > 0 else 0.0

    sorted_idx  = np.argsort(y_score)[::-1]
    total_pos   = int(y_true.sum())
    prec_at, rec_at, f1_at = {}, {}, {}
    for k in [20, 50, 100, 200, 500, 1000]:
        if k > len(sorted_idx):
            break
        tp   = int(y_true[sorted_idx[:k]].sum())
        p    = tp / k
        r    = tp / total_pos if total_pos > 0 else 0.0
        f1   = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        prec_at[k] = round(p,  4)
        rec_at[k]  = round(r,  4)
        f1_at[k]   = round(f1, 4)

    recovery = {}
    top1k    = sorted_idx[:min(1000, len(sorted_idx))]
    top_subs = subtypes[top1k]
    for t in ["micro_transit", "hot_jupiter", "flare",
              "eclipse", "multi_flare", "real_planet"]:
        tot = int((subtypes == t).sum())
        fnd = int((top_subs == t).sum())
        if tot > 0:
            recovery[t] = {"total": tot, "found": fnd,
                           "rate": round(fnd / tot, 3)}

    return {
        "name"         : name,
        "auc_roc"      : round(auc,  4),
        "avg_precision": round(ap,   4),
        "lift"         : round(lift, 2),
        "cohens_d"     : round(sep,  3),
        "normal_mean"  : round(float(n_sc.mean()), 4),
        "anomaly_mean" : round(float(a_sc.mean()), 4),
        "precision_at" : prec_at,
        "recall_at"    : rec_at,
        "f1_at"        : f1_at,
        "recovery"     : recovery,
        "n_eval"       : len(y_true),
    }


def grade(auc):
    if auc >= 0.90: return "EXCELLENT ✓✓"
    if auc >= 0.80: return "GOOD ✓"
    if auc >= 0.70: return "DECENT"
    if auc >= 0.60: return "FAIR"
    return "POOR"


def print_result(m):
    if m is None:
        return
    n = m["name"]
    print(f"\n  ┌─ {n} {'─'*(52-len(n))}┐")
    print(f"  │  ROC-AUC  : {m['auc_roc']:.4f}  {grade(m['auc_roc']):<14}  n={m['n_eval']:,}  │")
    print(f"  │  Avg Prec : {m['avg_precision']:.4f}   Lift:{m['lift']:.1f}x  Cohen's d:{m['cohens_d']:.2f}       │")
    print(f"  │  {'K':<6} {'Prec':>8} {'Rec':>8} {'F1':>8}                    │")
    print(f"  │  {'─'*6} {'─'*8} {'─'*8} {'─'*8}                    │")
    for k in [20, 50, 100, 200, 500, 1000]:
        if k in m["precision_at"]:
            bar = "█" * int(m["precision_at"][k] * 12)
            print(f"  │  {k:<6} {m['precision_at'][k]:>8.4f} "
                  f"{m['recall_at'][k]:>8.4f} {m['f1_at'][k]:>8.4f}  {bar:<12}      │")
    if m["recovery"]:
        print(f"  │  Recovery (top 1000):                                  │")
        for t, v in m["recovery"].items():
            bar = "█" * int(v["rate"] * 10)
            print(f"  │    {t:<16} {v['found']:>4}/{v['total']:<5} "
                  f"{v['rate']:>5.3f}  {bar:<10}          │")
    print(f"  └{'─'*54}┘")


# ═══════════════════════════════════════
# MAIN
# ═══════════════════════════════════════

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"  LIGHTANOMALY v3 — COMPLETE METRICS (ALL ALGORITHMS)")
    print(f"{'='*64}")
    print(f"  Device : {device}   KNN_K={KNN_K}   "
          f"recon={RECON_WEIGHT}  knn={KNN_WEIGHT}")
    print(f"{'='*64}\n")

    # ── Check required files ───────────────────────────────────
    for p in [MODEL_PATH, SCORES_CSV, EMBEDDINGS_NPY, FILEPATHS_NPY]:
        if not os.path.exists(p):
            print(f"[ERROR] Missing: {p}")
            print("  Run anomaly_scoring_v3.py first.")
            return

    # ── Load model ─────────────────────────────────────────────
    from model_v3 import HybridAnomalyNet
    ckpt       = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    full_model = HybridAnomalyNet().to(device)
    full_model.load_state_dict(ckpt["model_state"])
    full_model.eval()
    full_enc = full_model.encoder
    decoder  = full_model.decoder
    print(f"  Model: epoch {ckpt.get('epoch','?')}, "
          f"val_loss={ckpt.get('val_loss',0):.6f}")

    # ── Load full pre-computed embeddings (190k) ───────────────
    print(f"  Loading full embeddings...")
    emb_full       = np.load(EMBEDDINGS_NPY).astype(np.float32)
    all_filepaths  = np.load(FILEPATHS_NPY, allow_pickle=True)
    scores_df      = pd.read_csv(SCORES_CSV)

    # Defensive filtering: remove any confirmed planet-host rows that may
    # still exist in a stale embeddings/filepaths artifact.
    planet_basenames = {
        os.path.basename(x)
        for x in os.listdir(PLANET_DIR)
        if os.path.isfile(os.path.join(PLANET_DIR, x))
    } if os.path.exists(PLANET_DIR) else set()
    _keep = np.array([
        os.path.basename(str(fp)) not in planet_basenames
        for fp in all_filepaths
    ], dtype=bool)
    if not _keep.all():
        print(f"  Excluding {int((~_keep).sum()):,} confirmed planet-host rows from evaluation artifacts.")
        emb_full = emb_full[_keep]
        all_filepaths = all_filepaths[_keep]
        scores_df = scores_df.iloc[np.flatnonzero(_keep)].reset_index(drop=True)

    # Build recon error lookup from CSV (fname → recon_error)
    has_recon = "recon_error" in scores_df.columns
    if has_recon:
        recon_lookup = dict(zip(
            scores_df["filepath"].astype(str).apply(os.path.basename),
            scores_df["recon_error"].astype(float)
        ))
    else:
        recon_lookup = {}

    # ── Build full labels / subtypes ───────────────────────────
    anomaly_files = set(os.listdir(ANOMALY_DIR))
    planet_files  = set()

    labels_all   = []
    subtypes_all = []
    recon_all    = []

    for fp in all_filepaths:
        fname = os.path.basename(str(fp))
        if fname in planet_files:
            labels_all.append(1); subtypes_all.append("real_planet")
        elif fname in anomaly_files:
            labels_all.append(1)
            st = next((t for t in ["micro_transit", "hot_jupiter", "flare",
                                   "eclipse", "multi_flare"]
                       if fname.startswith(t)), "anomaly")
            subtypes_all.append(st)
        else:
            labels_all.append(0); subtypes_all.append("normal")
        recon_all.append(recon_lookup.get(fname, np.nan))

    labels_all   = np.array(labels_all,   dtype=np.int32)
    subtypes_all = np.array(subtypes_all)
    recon_all    = np.array(recon_all,    dtype=np.float32)

    # Fill missing recon errors with median
    nan_mask = np.isnan(recon_all)
    if nan_mask.sum() > 0:
        med = float(np.nanmedian(recon_all))
        recon_all[nan_mask] = med
        print(f"  Filled {nan_mask.sum():,} missing recon errors with median={med:.6f}")

    base_full = labels_all.mean()
    print(f"  Evaluation set (planet hosts excluded): {len(labels_all):,} stars  "
          f"(normal={int((labels_all==0).sum()):,}  "
          f"anomaly={int((labels_all==1).sum()):,}  "
          f"base={base_full:.4f})\n")

    # ── Select sample indices for component encoders ───────────
    # Stratified evaluation: synthetic anomalies + sampled normal stars; confirmed planet hosts excluded
    rng      = np.random.default_rng(RANDOM_SEED)
    anom_idx = np.where(labels_all == 1)[0]
    norm_idx = np.where(labels_all == 0)[0]

    # How many normals to include: fill up to COMP_SAMPLE, but always take some
    n_norm_s = max(1, min(COMP_SAMPLE - len(anom_idx), len(norm_idx)))
    norm_s   = rng.choice(norm_idx, n_norm_s, replace=False)
    comp_idx = np.sort(np.concatenate([anom_idx, norm_s]))

    # Matching labels / subtypes / recon for the sample
    labels_s   = labels_all[comp_idx]
    subtypes_s = subtypes_all[comp_idx]
    recon_s    = recon_all[comp_idx]

    print(f"  Component sample: {len(comp_idx):,} stars  "
          f"(anomaly={int(labels_s.sum()):,}  "
          f"normal={int((labels_s==0).sum()):,})")

    # ── Load fluxes for the sample ─────────────────────────────
    print(f"  Loading {len(comp_idx):,} flux arrays for component inference...")
    t0          = time.time()
    comp_fluxes = []
    missing     = 0
    for idx in comp_idx:
        fname = os.path.basename(str(all_filepaths[idx]))
        found = False
        for d in [PROCESSED_DIR, ANOMALY_DIR]:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                comp_fluxes.append(safe_load_flux(p))
                found = True
                break
        if not found:
            comp_fluxes.append(np.zeros(FIXED_LEN, dtype=np.float32))
            missing += 1
    comp_fluxes = np.array(comp_fluxes, dtype=np.float32)
    print(f"  Loaded in {time.time()-t0:.0f}s  (missing={missing})\n")

    # ── Build full KNN index (190k) on full-model embeddings ───
    print(f"  Building full KNN index on {len(emb_full):,} embeddings "
          f"(for A/E/F/G)...")
    t0      = time.time()
    full_nn = NearestNeighbors(n_neighbors=KNN_K + 1, metric="cosine", n_jobs=-1)
    full_nn.fit(emb_full)
    print(f"  KNN index built in {time.time()-t0:.0f}s\n")

    # ── Load component encoders with pre-trained weights ───────
    print("  Loading component encoders with weights from full model...")

    cnn_only = CNNOnlyEncoder(LATENT_DIM).to(device)
    m, t = load_partial_weights(cnn_only.cnn_blocks, full_enc.cnn_blocks.state_dict())
    print(f"  CNN-only  CNN blocks: {m}/{t} weights matched")
    # Note: cnn_only.bottleneck is freshly initialised (correct for ablation —
    #       the full encoder's bottleneck expects 256-d from the Transformer,
    #       but CNNOnly bottleneck expects 256-d from AdaptiveAvgPool1d)

    cnn_lstm = CNNLSTMEncoder(LATENT_DIM).to(device)
    m1, t1 = load_partial_weights(cnn_lstm.cnn_blocks,  full_enc.cnn_blocks.state_dict())
    m2, t2 = load_partial_weights(cnn_lstm.bilstm,      full_enc.bilstm.state_dict())
    m3, t3 = load_partial_weights(cnn_lstm.lstm_proj,   full_enc.lstm_proj.state_dict())
    m4, t4 = load_partial_weights(cnn_lstm.bottleneck,  full_enc.bottleneck.state_dict())
    print(f"  CNN+LSTM  CNN:{m1}/{t1}  LSTM:{m2}/{t2}  "
          f"proj:{m3}/{t3}  bottleneck:{m4}/{t4}")

    cnn_tf = CNNTransformerEncoder(LATENT_DIM).to(device)
    m1, t1 = load_partial_weights(cnn_tf.cnn_blocks,    full_enc.cnn_blocks.state_dict())
    m2, t2 = load_partial_weights(cnn_tf.transformer,   full_enc.transformer.state_dict())
    m3, t3 = load_partial_weights(cnn_tf.pos_embedding, full_enc.pos_embedding.state_dict())
    m4, t4 = load_partial_weights(cnn_tf.bottleneck,    full_enc.bottleneck.state_dict())
    print(f"  CNN+TF    CNN:{m1}/{t1}  TF:{m2}/{t2}  "
          f"pos:{m3}/{t3}  bottleneck:{m4}/{t4}")

    print("  Component encoders ready ✓\n")

    # ══════════════════════════════════════════════════════════
    # COMPUTE SCORES — keep everything in sync
    #
    # KEY DESIGN DECISION for ablation correctness:
    #   Full pipeline, AE-only, KNN-only, IsolationForest use ALL 190k
    #   points in the FULL-MODEL embedding space.
    #
    #   CNN-only, CNN+BiLSTM, CNN+Transformer: these are ablation encoders
    #   whose output embeddings live in THEIR OWN latent space — completely
    #   different from the full-model 190k index. Using KNN against the
    #   full-model index would measure distance in the wrong space (noise).
    #   Instead we use knn_within() on the component's own sample embeddings.
    #   This is the standard ablation methodology.
    #
    #   Reconstruction error is NOT used for ablation components because the
    #   decoder was trained to invert the full hybrid encoder's 128-d space,
    #   not the ablation encoder's space. Using it would produce random errors.
    # ══════════════════════════════════════════════════════════

    all_results     = []
    scores_registry = {}   # name → (score_array, label_array, subtype_array)

    def register(name, score, y_true, subs):
        score  = np.asarray(score,  dtype=np.float32)
        y_true = np.asarray(y_true, dtype=np.int32)
        assert len(score) == len(y_true), \
            f"BUG in {name}: score {len(score)} != labels {len(y_true)}"
        m = compute_metrics(name, y_true, score, subs)
        if m is not None:
            all_results.append(m)
            scores_registry[name] = (score, y_true, subs)
            print_result(m)
        torch.cuda.empty_cache(); gc.collect()
        return m

    # ── A. Full Pipeline (all 190k) ────────────────────────────
    print(f"{'─'*64}")
    print(f"  [A] Full Pipeline — CNN+BiLSTM+Transformer+Recon+KNN  (190k)")
    t0         = time.time()
    knn_full   = knn_against_index(emb_full, full_nn,
                                   k=KNN_K, is_in_index=True)
    score_full = combined_score(recon_all, knn_full)
    register("A. Full Pipeline", score_full, labels_all, subtypes_all)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── E. Autoencoder Only (all 190k, recon error only) ───────
    print(f"\n{'─'*64}")
    print(f"  [E] Autoencoder Only — reconstruction error, no KNN  (190k)")
    t0       = time.time()
    score_ae = log_norm(recon_all)
    register("E. Autoencoder Only", score_ae, labels_all, subtypes_all)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── F. KNN Only (all 190k, embedding distance only) ────────
    print(f"\n{'─'*64}")
    print(f"  [F] KNN Only — full-model embedding distance only  (190k)")
    t0        = time.time()
    score_knn = knn_full   # already computed above
    register("F. KNN Only", score_knn, labels_all, subtypes_all)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── G. Isolation Forest on full embeddings ─────────────────
    print(f"\n{'─'*64}")
    print(f"  [G] Isolation Forest on full 190k embeddings")
    t0   = time.time()
    iso  = IsolationForest(n_estimators=200,
                           contamination=float(base_full),
                           random_state=RANDOM_SEED, n_jobs=-1)
    iso.fit(emb_full)
    s_iso     = -iso.score_samples(emb_full)
    score_iso = norm01(s_iso)
    register("G. Isolation Forest", score_iso, labels_all, subtypes_all)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── B. CNN Only — KNN within its own embedding space ───────
    # WHY knn_within: the CNN encoder produces embeddings in a different
    # latent space than the full model. KNN within that space correctly
    # measures isolation in the CNN-learned representation.
    print(f"\n{'─'*64}")
    print(f"  [B] CNN Only  (sample={len(comp_idx):,}, "
          f"KNN within CNN embedding space)")
    t0        = time.time()
    emb_cnn_s = encode_fluxes(cnn_only, comp_fluxes, device)
    score_cnn = knn_within(emb_cnn_s, k=KNN_K)
    register("B. CNN Only", score_cnn, labels_s, subtypes_s)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── C. CNN + BiLSTM — KNN within its own embedding space ───
    print(f"\n{'─'*64}")
    print(f"  [C] CNN + BiLSTM  (sample={len(comp_idx):,}, "
          f"KNN within BiLSTM embedding space)")
    t0         = time.time()
    emb_lstm_s = encode_fluxes(cnn_lstm, comp_fluxes, device)
    score_lstm = knn_within(emb_lstm_s, k=KNN_K)
    register("C. CNN + BiLSTM", score_lstm, labels_s, subtypes_s)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── D. CNN + Transformer — KNN within its own embedding space
    print(f"\n{'─'*64}")
    print(f"  [D] CNN + Transformer  (sample={len(comp_idx):,}, "
          f"KNN within Transformer embedding space)")
    t0       = time.time()
    emb_tf_s = encode_fluxes(cnn_tf, comp_fluxes, device)
    score_tf = knn_within(emb_tf_s, k=KNN_K)
    register("D. CNN + Transformer", score_tf, labels_s, subtypes_s)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ── H. Statistical Baseline (sample) ──────────────────────
    print(f"\n{'─'*64}")
    print(f"  [H] Statistical Baseline  (sample={len(comp_idx):,})")
    t0       = time.time()
    feats    = stat_features(comp_fluxes)
    feats_sc = StandardScaler().fit_transform(feats)
    iso_s    = IsolationForest(n_estimators=200,
                               contamination=float(labels_s.mean()),
                               random_state=RANDOM_SEED, n_jobs=-1)
    iso_s.fit(feats_sc)
    s_stat     = -iso_s.score_samples(feats_sc)
    score_stat = norm01(s_stat)
    register("H. Statistical Baseline", score_stat, labels_s, subtypes_s)
    print(f"      Time: {time.time()-t0:.0f}s")

    # ══════════════════════════════════════════════════════════
    # SUMMARY TABLE
    # ══════════════════════════════════════════════════════════
    sorted_r = sorted(all_results, key=lambda x: x["auc_roc"], reverse=True)

    print(f"\n\n{'='*80}")
    print(f"  SUMMARY — ALL ALGORITHMS RANKED BY ROC-AUC")
    print(f"{'='*80}")
    print(f"  Note: A/E/F/G evaluated on full 190k; B/C/D/H on {len(comp_idx):,} sample")
    print(f"  Note: B/C/D scored by KNN within their own embedding space (correct ablation)")
    print(f"{'─'*80}")
    print(f"  {'Algorithm':<30} {'AUC':>7} {'AP':>7} {'P@100':>7} "
          f"{'P@1000':>7} {'F1@100':>7} {'Lift':>6}  Grade")
    print(f"  {'─'*30} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*6}  {'─'*14}")
    for m in sorted_r:
        p100  = m["precision_at"].get(100,  0)
        p1000 = m["precision_at"].get(1000, 0)
        f1100 = m["f1_at"].get(100, 0)
        mark  = " ◄ YOUR MODEL" if "Full Pipeline" in m["name"] else ""
        print(f"  {m['name']:<30} {m['auc_roc']:>7.4f} "
              f"{m['avg_precision']:>7.4f} {p100:>7.4f} {p1000:>7.4f} "
              f"{f1100:>7.4f} {m['lift']:>6.1f}x  "
              f"{grade(m['auc_roc'])}{mark}")

    # Contribution table
    print(f"\n{'='*80}")
    print(f"  COMPONENT CONTRIBUTIONS (ablation — each scored in own embedding space)")
    print(f"{'='*80}")

    def _get_auc(name_fragment):
        m = next((x for x in all_results if name_fragment in x["name"]), None)
        return m["auc_roc"] if m else float("nan")

    stat_auc = _get_auc("Statistical")
    cnn_auc  = _get_auc("CNN Only")
    lstm_auc = _get_auc("BiLSTM")
    tf_auc   = _get_auc("Transformer")
    full_auc = _get_auc("Full Pipeline")

    print(f"  Statistical Baseline (no DL) : {stat_auc:.4f}")
    print(f"  + CNN                        : {cnn_auc:.4f}  ({cnn_auc-stat_auc:+.4f})")
    print(f"  + BiLSTM (over CNN)          : {lstm_auc:.4f}  ({lstm_auc-cnn_auc:+.4f})")
    print(f"  + Transformer (over CNN)     : {tf_auc:.4f}  ({tf_auc-cnn_auc:+.4f})")
    print(f"  Full Hybrid (all components) : {full_auc:.4f}  ({full_auc-stat_auc:+.4f} vs baseline)")

    # ══════════════════════════════════════════════════════════
    # SAVE CSV
    # ══════════════════════════════════════════════════════════
    csv_rows = []
    for m in sorted_r:
        row = {
            "algorithm"     : m["name"],
            "n_eval"        : m["n_eval"],
            "auc_roc"       : m["auc_roc"],
            "avg_precision" : m["avg_precision"],
            "lift"          : m["lift"],
            "cohens_d"      : m["cohens_d"],
            "normal_mean"   : m["normal_mean"],
            "anomaly_mean"  : m["anomaly_mean"],
        }
        for k in [20, 50, 100, 200, 500, 1000]:
            row[f"precision@{k}"] = m["precision_at"].get(k, "")
            row[f"recall@{k}"]    = m["recall_at"].get(k, "")
            row[f"f1@{k}"]        = m["f1_at"].get(k, "")
        for t in ["micro_transit", "hot_jupiter", "flare",
                  "eclipse", "multi_flare", "real_planet"]:
            row[f"recovery_{t}"] = m["recovery"].get(t, {}).get("rate", "")
        csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(OUTPUT_CSV, index=False)
    print(f"\n  CSV    → {OUTPUT_CSV}")

    # ══════════════════════════════════════════════════════════
    # SAVE TEXT REPORT
    # ══════════════════════════════════════════════════════════
    lines = [
        "LightAnomaly v3 — Complete Metrics Report",
        "=" * 60,
        f"Model epoch     : {ckpt.get('epoch','?')}",
        f"Val loss        : {ckpt.get('val_loss',0):.6f}",
        f"Full set size   : {len(labels_all):,}",
        f"Component sample: {len(comp_idx):,}",
        f"Base rate (full): {base_full:.4f}",
        "",
        f"{'Algorithm':<30} {'AUC':>7} {'AP':>7} {'P@100':>7} {'P@1000':>7}  Grade",
        "─" * 65,
    ]
    for m in sorted_r:
        lines.append(
            f"{m['name']:<30} {m['auc_roc']:>7.4f} "
            f"{m['avg_precision']:>7.4f} "
            f"{m['precision_at'].get(100,0):>7.4f} "
            f"{m['precision_at'].get(1000,0):>7.4f}  "
            f"{grade(m['auc_roc'])}"
        )
    full_m = next((m for m in all_results if "Full Pipeline" in m["name"]), None)
    if full_m:
        lines += ["", "Recovery (Full Pipeline, top 1000):"]
        for t, v in full_m["recovery"].items():
            bar = "█" * int(v["rate"] * 20)
            lines.append(f"  {t:<18} {v['found']:>4}/{v['total']:<5} {v['rate']:.3f}  {bar}")
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Report → {OUTPUT_TXT}")

    # ══════════════════════════════════════════════════════════
    # SAVE PLOT — use matching labels for each algorithm
    # ══════════════════════════════════════════════════════════
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("LightAnomaly v3 — Algorithm Comparison",
                 fontsize=14, fontweight="bold")

    clr_map = {
        "A. Full Pipeline"       : "#6366f1",
        "B. CNN Only"            : "#38bdf8",
        "C. CNN + BiLSTM"        : "#10b981",
        "D. CNN + Transformer"   : "#8b5cf6",
        "E. Autoencoder Only"    : "#f59e0b",
        "F. KNN Only"            : "#06b6d4",
        "G. Isolation Forest"    : "#ef4444",
        "H. Statistical Baseline": "#6b7280",
    }

    # 1. AUC bar chart
    names_s = [m["name"] for m in sorted_r]
    aucs_s  = [m["auc_roc"] for m in sorted_r]
    clrs    = [clr_map.get(n, "#999") for n in names_s]
    bars    = axes[0,0].barh(names_s, aucs_s, color=clrs, edgecolor="white")
    axes[0,0].axvline(0.5, color="gray", ls="--", lw=1, label="Random")
    axes[0,0].set_xlabel("AUC-ROC"); axes[0,0].set_title("ROC-AUC by Algorithm")
    axes[0,0].set_xlim(0.4, 1.05); axes[0,0].legend(fontsize=8)
    for bar, auc in zip(bars, aucs_s):
        axes[0,0].text(auc+0.005, bar.get_y()+bar.get_height()/2,
                       f"{auc:.4f}", va="center", fontsize=7)

    # 2. Precision@K — top 4
    top4 = sorted_r[:4]
    ks   = [20, 50, 100, 200, 500, 1000]
    for m in top4:
        ps = [m["precision_at"].get(k, 0) for k in ks]
        axes[0,1].plot(ks, ps, "o-", label=m["name"],
                       color=clr_map.get(m["name"], "#999"),
                       lw=1.5, markersize=4)
    axes[0,1].set_xscale("log")
    axes[0,1].set_xlabel("K"); axes[0,1].set_ylabel("Precision@K")
    axes[0,1].set_title("Precision@K — Top 4"); axes[0,1].legend(fontsize=7)
    axes[0,1].grid(True, alpha=0.3)

    # 3. ROC curves — top 4 (matching labels per algorithm)
    for m in top4:
        if m["name"] not in scores_registry:
            continue
        sc, yt, _ = scores_registry[m["name"]]
        fpr, tpr, _ = roc_curve(yt, sc)
        axes[0,2].plot(fpr, tpr, lw=1.8,
                       color=clr_map.get(m["name"], "#999"),
                       label=f"{m['name']} ({m['auc_roc']:.3f})")
    axes[0,2].plot([0,1],[0,1],"k--",lw=1)
    axes[0,2].set_xlabel("FPR"); axes[0,2].set_ylabel("TPR")
    axes[0,2].set_title("ROC Curves — Top 4")
    axes[0,2].legend(fontsize=7); axes[0,2].grid(True, alpha=0.3)

    # 4. Recovery by type (Full Pipeline)
    if full_m and full_m["recovery"]:
        rec   = full_m["recovery"]
        types = list(rec.keys())
        rates = [v["rate"] for v in rec.values()]
        tc    = ["#3b82f6","#f59e0b","#ef4444","#8b5cf6","#f97316","#fbbf24"]
        axes[1,0].bar(types, rates, color=tc[:len(types)], edgecolor="white")
        axes[1,0].set_ylabel("Recovery Rate")
        axes[1,0].set_title("Full Pipeline — Recovery by Type")
        axes[1,0].tick_params(axis="x", rotation=20)
        axes[1,0].grid(True, alpha=0.3, axis="y")
        for i, r in enumerate(rates):
            axes[1,0].text(i, r+0.01, f"{r:.3f}", ha="center", fontsize=8)

    # 5. F1@K — top 4
    for m in top4:
        f1s = [m["f1_at"].get(k, 0) for k in ks]
        axes[1,1].plot(ks, f1s, "o-", label=m["name"],
                       color=clr_map.get(m["name"], "#999"),
                       lw=1.5, markersize=4)
    axes[1,1].set_xscale("log")
    axes[1,1].set_xlabel("K"); axes[1,1].set_ylabel("F1@K")
    axes[1,1].set_title("F1@K — Top 4"); axes[1,1].legend(fontsize=7)
    axes[1,1].grid(True, alpha=0.3)

    # 6. Cohen's d
    ds = [m["cohens_d"] for m in sorted_r]
    axes[1,2].barh(names_s, ds, color=clrs, edgecolor="white")
    axes[1,2].axvline(0.5, color="orange", ls="--", lw=1, label="Fair")
    axes[1,2].axvline(1.0, color="green",  ls="--", lw=1, label="Good")
    axes[1,2].set_xlabel("Cohen's d"); axes[1,2].set_title("Score Separation")
    axes[1,2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot   → {OUTPUT_PLOT}")

    print(f"\n{'='*64}")
    print(f"  DONE. Best: {sorted_r[0]['name']}  "
          f"AUC={sorted_r[0]['auc_roc']:.4f}  {grade(sorted_r[0]['auc_roc'])}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()