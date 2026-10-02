"""
=============================================================
classify_anomalies.py — Rule-Based Anomaly Type Classification (FIXED)
Project: LightAnomaly v3
=============================================================

FIXES:
- Uses prominence-based peak detection (not just height)
- Filters noise peaks by requiring significant prominence + width
- Checks flare asymmetry (rise/decay ratio) more strictly
- Requires multi-flare peaks to be well-separated in time
- Adds residual energy check to reject pure-noise classifications
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import find_peaks, peak_prominences, peak_widths

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
SCORES_CSV    = "Results/anomaly_scores_v3.csv"
OUTPUT_CSV    = "Results/classified_anomalies.csv"
PLOT_DIR      = "Datasets/Plots/classified"
TOP_K         = 100

# Stricter thresholds — prevents noise from being misclassified
TRANSIT_DEPTH_THRESH   = 0.003    # 0.3% depth minimum
TRANSIT_WIDTH_MAX      = 60       # transit dips must be narrow (5-60 timesteps)
ECLIPSE_WIDTH_THRESH   = 80       # wider dip required (timesteps)
FLARE_RISE_MAX         = 8        # max rise time (timesteps)
FLARE_DECAY_MIN        = 10       # min decay time (timesteps)
FLARE_WIDTH_MAX        = 80       # max flare width (timesteps) - rejects flat baselines
FLARE_ASYMMETRY_MIN    = 2.0      # decay/rise ratio must exceed this
MULTI_FLARE_COUNT_MIN  = 3        # need 3+ significant peaks
MULTI_FLARE_MIN_SEP    = 50       # min separation between peaks (timesteps)
PEAK_PROMINENCE_FACTOR = 8.0      # peak prominence must be > 8σ (was 3σ — too low for noise)
PEAK_PROMINENCE_MIN    = 0.005    # absolute minimum prominence (0.5%) to avoid baseline fluctuations
PEAK_WIDTH_MIN         = 5        # min peak width (timesteps) to reject single-bin noise
# Expected noise peaks for 4096 Gaussian samples at 8σ prominence: ~0
# This effectively requires REAL signal, not noise fluctuations

os.makedirs(PLOT_DIR, exist_ok=True)
# ─────────────────────────────────────────


def load_top_k(scores_csv, top_k=TOP_K):
    df = pd.read_csv(scores_csv)
    df = df.sort_values("anomaly_score", ascending=False)
    return df.head(top_k).reset_index(drop=True)


def find_file_path(filename, search_dirs):
    for d in search_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None


def classify_residual(residual):
    """
    Rule-based classification of residual pattern.
    Uses prominence + width + asymmetry to reject noise.
    Returns: (type_name, confidence_score)
    """
    res = residual.copy()
    
    # Robust noise estimation using MAD (not inflated by signal)
    res_median = np.median(res)
    res_mad = np.median(np.abs(res - res_median)) * 1.4826  # MAD to std equivalent
    res_std = max(res_mad, 1e-6)
    res_mean = np.mean(res)

    if res_std == 0:
        return "unknown", 0.0

    # Overall residual SNR check — if residual is mostly noise, return unknown
    peak_mask = np.abs(res - res_mean) > 3 * res_std
    if peak_mask.sum() < 10:  # fewer than 10 points above 3σ
        return "unknown", 0.0

    # Find POSITIVE peaks (flares) with prominence filtering
    # Height threshold: mean + 3σ
    height_thresh_pos = res_mean + 3 * res_std
    prom_thresh = max(PEAK_PROMINENCE_FACTOR * res_std, PEAK_PROMINENCE_MIN)

    pos_peaks, pos_props = find_peaks(
        res,
        height=height_thresh_pos,
        distance=20,                    # min 20 timesteps between peaks
        prominence=prom_thresh,
        width=PEAK_WIDTH_MIN
    )

    # Find NEGATIVE peaks (dips/transits/eclipses) with prominence filtering
    height_thresh_neg = -(res_mean + 3 * res_std)
    neg_peaks, neg_props = find_peaks(
        -res,
        height=height_thresh_neg,
        distance=20,
        prominence=prom_thresh,
        width=PEAK_WIDTH_MIN
    )

    n_pos = len(pos_peaks)
    n_neg = len(neg_peaks)

    # If no significant peaks found, it's unknown (noise)
    if n_pos == 0 and n_neg == 0:
        return "unknown", 0.0

    # ─── Helper: analyze flare asymmetry ───
    def analyze_flare_asymmetry(peak_idx, signal, window=60):
        """Return (rise_time, decay_time, asymmetry_ratio) or (None, None, None)"""
        start = max(0, peak_idx - window)
        end = min(len(signal), peak_idx + window)
        seg = signal[start:end]
        if len(seg) < 10:
            return None, None, None

        peak_rel = peak_idx - start
        # Rise: from start to peak
        rise_part = seg[:peak_rel+1]
        # Decay: from peak to end
        decay_part = seg[peak_rel:]

        # Find where rise crosses half-max (more robust than just peak index)
        peak_val = signal[peak_idx]
        half_max = (res_mean + peak_val) / 2

        # Rise time: samples from half-max crossing to peak
        rise_cross = np.where(rise_part >= half_max)[0]
        if len(rise_cross) == 0:
            rise_time = peak_rel
        else:
            rise_time = peak_rel - rise_cross[0]

        # Decay time: samples from peak to half-max crossing
        decay_cross = np.where(decay_part <= half_max)[0]
        if len(decay_cross) == 0:
            decay_time = len(decay_part) - 1
        else:
            decay_time = decay_cross[0]

        if rise_time <= 0:
            return None, None, None

        asymmetry = decay_time / rise_time
        return rise_time, decay_time, asymmetry

    # ─── 1. MULTI-FLARE: 3+ well-separated positive peaks ───
    if n_pos >= MULTI_FLARE_COUNT_MIN:
        # Check separation between peaks
        pos_seps = np.diff(pos_peaks)
        well_separated = np.sum(pos_seps >= MULTI_FLARE_MIN_SEP)
        # Check peak widths - reject flat baselines (width > FLARE_WIDTH_MAX)
        pos_widths = pos_props.get("widths", np.array([]))
        valid_width = len(pos_widths) == n_pos and np.all(pos_widths <= FLARE_WIDTH_MAX)
        # Require most peaks to be well-separated AND have valid width
        if well_separated >= MULTI_FLARE_COUNT_MIN - 1 and valid_width:
            return "multi_flare", min(0.9, 0.5 + 0.1 * n_pos)

    # ─── 2. SINGLE/DOUBLE FLARE: asymmetric positive spike ───
    if 1 <= n_pos <= 2:
        for p_idx in pos_peaks:
            rise_time, decay_time, asymmetry = analyze_flare_asymmetry(p_idx, res)
            if rise_time is not None:
                # Flare: fast rise, slow decay (asymmetry > 2)
                if (rise_time <= FLARE_RISE_MAX and
                    decay_time >= FLARE_DECAY_MIN and
                    asymmetry >= FLARE_ASYMMETRY_MIN):
                    conf = 0.85 if n_pos == 1 else 0.75
                    return "flare", conf

    # ─── 3. ECLIPSE: wide symmetric negative dip ───
    if n_neg >= 1:
        # Find deepest dip
        deepest_idx = neg_peaks[np.argmax(neg_props["prominences"])]
        dip_prominence = neg_props["prominences"][np.argmax(neg_props["prominences"])]

        # Measure width at half-prominence (more robust than half-depth)
        half_prom = dip_prominence / 2
        left_idx = deepest_idx
        right_idx = deepest_idx

        # Walk left until signal rises above half-prominence from baseline
        while left_idx > 0 and (res_mean - res[left_idx]) > half_prom:
            left_idx -= 1
        # Walk right
        while right_idx < len(res) - 1 and (res_mean - res[right_idx]) > half_prom:
            right_idx += 1

        width = right_idx - left_idx

        if width > ECLIPSE_WIDTH_THRESH:
            # Check symmetry: left and right wings should be similar
            left_wing = deepest_idx - left_idx
            right_wing = right_idx - deepest_idx
            symmetry = min(left_wing, right_wing) / max(left_wing, right_wing) if max(left_wing, right_wing) > 0 else 0
            if symmetry > 0.4:  # reasonably symmetric
                return "eclipse", 0.85

    # ─── 4. TRANSIT: periodic dips or deep single dip ───
    if n_neg >= 1:
        # Check widths of negative peaks - transit dips must be narrow
        neg_widths = neg_props.get("widths", np.array([]))
        
        # Check for periodicity (multiple dips with consistent spacing AND narrow width)
        if n_neg >= 2:
            spacings = np.diff(neg_peaks)
            if len(spacings) >= 2:
                spacing_cv = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else 1
                # Check that most dips are narrow (transit-like)
                narrow_dips = np.sum(neg_widths < TRANSIT_WIDTH_MAX) if len(neg_widths) == n_neg else 0
                if spacing_cv < 0.25 and narrow_dips >= n_neg - 1:  # tight periodicity + narrow
                    return "transit", 0.82

        # Deep single dip (transit-like) - must be narrow
        max_dip_prom = np.max(neg_props["prominences"])
        # Find the index of max prominence
        max_prom_idx = np.argmax(neg_props["prominences"])
        if max_dip_prom > TRANSIT_DEPTH_THRESH * 3:
            # Check width of this specific dip
            if len(neg_widths) == n_neg and neg_widths[max_prom_idx] < TRANSIT_WIDTH_MAX:
                return "transit", 0.70

    return "unknown", 0.0


def plot_classification(flux_orig, flux_recon, residual,
                        filename, rank, score, class_type, confidence, save_dir):
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    title_name = filename[:30]
    fig.suptitle(
        f"Rank #{rank} | {title_name} | Score: {score:.4f} | "
        f"Type: {class_type.upper()} (conf: {confidence:.2f})",
        fontsize=11, fontweight="bold"
    )

    axes[0].plot(flux_orig,  color="steelblue",  lw=0.6)
    axes[0].set_title("Original Light Curve")
    axes[0].set_ylabel("Norm. Flux")
    axes[0].axhline(0, color="gray", lw=0.4, ls="--")

    axes[1].plot(flux_orig,  color="steelblue",   lw=0.5, alpha=0.5, label="Original")
    axes[1].plot(flux_recon, color="darkorange",  lw=0.7, label="Reconstruction")
    axes[1].set_title("Model Reconstruction")
    axes[1].set_ylabel("Norm. Flux")
    axes[1].legend(fontsize=9)

    axes[2].plot(residual, color="crimson", lw=0.7)
    axes[2].set_title("Residual |Original − Reconstruction|")
    axes[2].set_ylabel("|Residual|")
    axes[2].axhline(0, color="gray", lw=0.4, ls="--")

    # Show detected peaks with prominence markers
    res_std  = np.std(residual)
    res_mean = np.mean(residual)
    thresh   = res_mean + 3 * res_std

    pos_peaks, _ = find_peaks(residual,  height=thresh, distance=20,
                               prominence=3*res_std, width=3)
    neg_peaks, _ = find_peaks(-residual, height=-thresh+res_mean, distance=20,
                               prominence=3*res_std, width=3)

    axes[3].plot(residual, color="crimson", lw=0.7, alpha=0.7)
    axes[3].axhline(thresh, color="orange", lw=0.8, ls="--",
                    label="3σ threshold")
    if len(pos_peaks) > 0:
        axes[3].plot(pos_peaks, residual[pos_peaks], "r^",
                     markersize=8, label=f"Flares ({len(pos_peaks)})")
    if len(neg_peaks) > 0:
        axes[3].plot(neg_peaks, residual[neg_peaks], "bv",
                     markersize=8, label=f"Dips ({len(neg_peaks)})")

    axes[3].set_title(f"Detected Features (prominence ≥ 3σ, width ≥ 3)")
    axes[3].set_ylabel("|Residual|")
    axes[3].set_xlabel("Timestep (0–4095)")
    axes[3].legend(fontsize=9)
    axes[3].axhline(0, color="gray", lw=0.4, ls="--")

    plt.tight_layout()
    safe = filename.replace(".npy","").replace("/","_")[:40]
    path = os.path.join(save_dir, f"rank_{rank:04d}_{safe}_{class_type}.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    return path


def main():
    print(f"\n{'='*62}")
    print(f"  CLASSIFY ANOMALIES v3 — Prominence-Based Classification")
    print(f"{'='*62}")
    print(f"  Input CSV           : {SCORES_CSV}")
    print(f"  Top K               : {TOP_K}")
    print(f"  Output CSV          : {OUTPUT_CSV}")
    print(f"  Peak prominence     : ≥{PEAK_PROMINENCE_FACTOR}σ (min {PEAK_PROMINENCE_MIN})")
    print(f"  Min peak width      : {PEAK_WIDTH_MIN} timesteps")
    print(f"  Max flare width     : {FLARE_WIDTH_MAX} timesteps")
    print(f"  Min peak separation : {MULTI_FLARE_MIN_SEP} timesteps")
    print(f"  Flare asymmetry     : decay/rise > {FLARE_ASYMMETRY_MIN}")
    print(f"  Transit width max   : {TRANSIT_WIDTH_MAX} timesteps")
    print(f"  Eclipse width min   : {ECLIPSE_WIDTH_THRESH} timesteps")
    print(f"{'='*62}\n")

    if not os.path.exists(SCORES_CSV):
        print(f"[ERROR] {SCORES_CSV} not found. Run anomaly_scoring_v3.py first.")
        return

    top_df = load_top_k(SCORES_CSV, TOP_K)
    print(f"  Loaded top {len(top_df)} candidates\n")

    search_dirs = [
        "Datasets/Kepler_Processed",
        "Datasets/Real_Planets",
        "Datasets/Anomalies",
    ]

    # ── Load v3 model ──────────────────────────────────────────────
    import torch
    from model_v3 import HybridAnomalyNet

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "Models/best_model_v3.pt"

    if not os.path.exists(model_path):
        print(f"[ERROR] {model_path} not found. Run train_v3.py first.")
        return

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model      = HybridAnomalyNet().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  Loaded v3 model — epoch {checkpoint['epoch']}, "
          f"val_loss={checkpoint['val_loss']:.6f}\n")

    results     = []
    type_counts = {"transit": 0, "flare": 0, "eclipse": 0,
                   "multi_flare": 0, "unknown": 0, "error": 0}

    for _, row in top_df.iterrows():
        filename = row["filepath"]
        rank     = int(row["rank"])
        score    = float(row["anomaly_score"])

        file_path = find_file_path(filename, search_dirs)
        if file_path is None:
            print(f"  [{rank:3d}] {filename} — FILE NOT FOUND")
            results.append({"filepath": filename, "anomaly_score": score,
                            "rank": rank, "classified_type": "error", "confidence": 0.0})
            type_counts["error"] += 1
            continue

        flux_orig = np.load(file_path)

        # Shape safety
        if len(flux_orig) != 4096:
            from scipy.interpolate import interp1d
            x_old     = np.linspace(0, 1, len(flux_orig))
            x_new     = np.linspace(0, 1, 4096)
            flux_orig = interp1d(x_old, flux_orig, kind="linear")(x_new).astype(np.float32)

        with torch.no_grad():
            x        = torch.tensor(flux_orig[np.newaxis, np.newaxis, :],
                                    dtype=torch.float32).to(device)
            _, x_recon, _ = model(x)
            flux_recon    = x_recon.cpu().numpy()[0, 0]

        residual   = np.abs(flux_orig - flux_recon)
        class_type, confidence = classify_residual(residual)
        type_counts[class_type] += 1

        results.append({
            "filepath"       : filename,
            "anomaly_score"  : round(score, 6),
            "rank"           : rank,
            "classified_type": class_type,
            "confidence"     : round(confidence, 3)
        })

        print(f"  [{rank:3d}] {filename[:55]}  →  "
              f"{class_type.upper()} (conf: {confidence:.2f})")

        plot_classification(flux_orig, flux_recon, residual,
                            filename, rank, score, class_type, confidence, PLOT_DIR)

    # Save CSV
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*62}")
    print(f"  CLASSIFICATION SUMMARY (Top {TOP_K})")
    print(f"{'='*62}")
    for t in ["transit", "flare", "eclipse", "multi_flare", "unknown", "error"]:
        count = type_counts.get(t, 0)
        bar = "█" * count
        print(f"  {t:15s}: {count:3d}  {bar}")
    print(f"  {'Total':15s}: {sum(type_counts.values())}")
    print(f"\n  Results CSV → {OUTPUT_CSV}")
    print(f"  Plots       → {PLOT_DIR}/")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()