"""
=============================================================
phase_fold.py — Phase Folding for Transit Candidate Verification
Project: LightAnomaly v2 — Self-Supervised Astronomical Light Curve Anomaly Detection
=============================================================

PURPOSE:
  For the top 200 anomaly candidates from anomaly_scores.csv,
  attempt phase folding to identify long-period planetary transit signals.

LOGIC:
  1. Read top 200 from Results/anomaly_scores.csv
  2. For each, load the original .npy file
  3. Run Lomb-Scargle periodogram (astropy.timeseries.LombScargle)
     with period range 1–400 days, assuming uniform 30-min cadence
  4. Take the top 3 candidate periods
  5. Phase-fold the light curve at each period
  6. Compute a "transit score": depth of minimum in phase-folded curve / noise level
  7. Flag as "planet candidate" if transit score > 5.0
  8. Save results to Results/phase_fold_results.csv with columns:
     filepath, best_period_days, transit_score, is_planet_candidate
  9. Save phase-fold plots for all candidates flagged as is_planet_candidate=True
     to Datasets/Plots/phase_fold/

RUN:
  python phase_fold.py
=============================================================
"""

import os
import csv
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astropy.timeseries import LombScargle

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
SCORES_CSV     = "Results/anomaly_scores_v3.csv"
RESULTS_DIR    = "Results"
PLOT_DIR       = "Datasets/Plots/phase_fold"
OUTPUT_CSV     = "Results/phase_fold_results.csv"

TOP_N          = 200          # top candidates to analyze
PERIOD_MIN     = 1.0          # days
PERIOD_MAX     = 400.0        # days
CADENCE_MIN    = 30.0         # minutes (Kepler long cadence)
TRANSIT_THRESH = 5.0          # transit score threshold for candidate flag
TOP_PERIODS    = 3            # number of candidate periods to test per target

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,    exist_ok=True)
# ─────────────────────────────────────────


def load_scores_csv(csv_path):
    """Load anomaly scores CSV and return top N candidates."""
    df = pd.read_csv(csv_path)
    # Sort by anomaly_score descending
    df = df.sort_values("anomaly_score", ascending=False)
    top_df = df.head(TOP_N).reset_index(drop=True)
    return top_df


def find_file_path(filename, search_dirs):
    """Find the full path of a .npy file across multiple directories."""
    for d in search_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None


def compute_lomb_scargle_periods(flux, period_min=PERIOD_MIN, period_max=PERIOD_MAX, cadence_min=CADENCE_MIN):
    """
    Compute Lomb-Scargle periodogram and return top candidate periods.
    
    Assumes uniform cadence. Time array in days.
    """
    n = len(flux)
    # Time in days (30-min cadence = 0.0208333 days per step)
    dt_days = cadence_min / (60 * 24)
    time = np.arange(n) * dt_days
    
    # Frequency range corresponding to period range
    freq_max = 1.0 / period_min
    freq_min = 1.0 / period_max
    
    # Use LombScargle
    ls = LombScargle(time, flux, normalization="psd")
    frequencies, power = ls.autopower(
        minimum_frequency=freq_min,
        maximum_frequency=freq_max,
        samples_per_peak=10
    )
    
    # Convert to periods
    periods = 1.0 / frequencies
    
    # Find peaks
    from scipy.signal import find_peaks
    peaks, properties = find_peaks(power, height=np.percentile(power, 90))
    
    if len(peaks) == 0:
        # Fallback: top power frequencies
        top_idx = np.argsort(power)[::-1][:TOP_PERIODS]
        return periods[top_idx], power[top_idx]
    
    # Sort peaks by power
    peak_powers = power[peaks]
    sorted_idx = np.argsort(peak_powers)[::-1]
    top_peaks = peaks[sorted_idx[:TOP_PERIODS]]
    
    return periods[top_peaks], power[top_peaks]


def phase_fold(flux, period_days, cadence_min=CADENCE_MIN):
    """
    Phase-fold light curve at given period.
    Returns phase (0-1) and folded flux arrays.
    """
    n = len(flux)
    dt_days = cadence_min / (60 * 24)
    time = np.arange(n) * dt_days
    
    phase = (time / period_days) % 1.0
    
    # Sort by phase
    sort_idx = np.argsort(phase)
    phase_sorted = phase[sort_idx]
    flux_sorted = flux[sort_idx]
    
    return phase_sorted, flux_sorted


def compute_transit_score(phase, flux):
    """
    Compute transit score = depth of minimum / noise level.
    
    For a binned phase-folded curve:
    - Bin the phase-folded curve into ~50 bins
    - Find the minimum bin flux (transit depth)
    - Noise = std of flux outside transit region
    - Score = depth / noise
    """
    # Bin into 50 phase bins
    n_bins = 50
    phase_bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (phase_bins[:-1] + phase_bins[1:]) / 2
    
    binned_flux = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = (phase >= phase_bins[i]) & (phase < phase_bins[i+1])
        if i == n_bins - 1:
            mask = (phase >= phase_bins[i]) & (phase <= phase_bins[i+1])
        if mask.any():
            binned_flux[i] = np.mean(flux[mask])
            bin_counts[i] = mask.sum()
        else:
            binned_flux[i] = np.nan
            bin_counts[i] = 0
    
    # Interpolate NaN bins
    valid = ~np.isnan(binned_flux)
    if valid.sum() < 3:
        return 0.0
    
    binned_flux = np.interp(bin_centers, bin_centers[valid], binned_flux[valid])
    
    # Find transit: minimum flux
    min_idx = np.argmin(binned_flux)
    transit_depth = np.median(binned_flux) - binned_flux[min_idx]
    
    # Noise: std of flux away from minimum
    # Exclude region around minimum (±5 bins)
    exclude_start = max(0, min_idx - 5)
    exclude_end = min(n_bins, min_idx + 6)
    noise_mask = np.ones(n_bins, dtype=bool)
    noise_mask[exclude_start:exclude_end] = False
    noise_level = np.std(binned_flux[noise_mask])
    
    if noise_level <= 0:
        return 0.0
    
    transit_score = transit_depth / noise_level
    return max(0.0, transit_score)


def plot_phase_fold(flux, period_days, transit_score, filename, save_dir, is_candidate):
    """Generate phase-fold plot for a candidate."""
    phase, folded_flux = phase_fold(flux, period_days)
    
    # Also create binned version for cleaner visualization
    n_bins = 100
    phase_bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (phase_bins[:-1] + phase_bins[1:]) / 2
    binned_flux = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = (phase >= phase_bins[i]) & (phase < phase_bins[i+1])
        if i == n_bins - 1:
            mask = (phase >= phase_bins[i]) & (phase <= phase_bins[i+1])
        if mask.any():
            binned_flux[i] = np.mean(folded_flux[mask])
        else:
            binned_flux[i] = np.nan
    
    # Interpolate
    valid = ~np.isnan(binned_flux)
    if valid.sum() >= 3:
        binned_flux = np.interp(bin_centers, bin_centers[valid], binned_flux[valid])
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Full phase-folded (raw points)
    axes[0].scatter(phase, folded_flux, s=1, alpha=0.3, color="steelblue", rasterized=True)
    axes[0].set_xlabel("Phase")
    axes[0].set_ylabel("Normalized Flux")
    axes[0].set_title(f"Phase-Folded Light Curve (P = {period_days:.3f} days)")
    axes[0].axhline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    
    # Binned phase-folded
    axes[1].plot(bin_centers, binned_flux, color="darkorange", linewidth=1.5)
    axes[1].set_xlabel("Phase")
    axes[1].set_ylabel("Normalized Flux (binned)")
    axes[1].set_title(f"Binned Phase Curve — Transit Score: {transit_score:.2f} {'★ CANDIDATE' if is_candidate else ''}")
    axes[1].axhline(0, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
    
    # Mark minimum
    if valid.sum() >= 3:
        min_idx = np.argmin(binned_flux)
        axes[1].plot(bin_centers[min_idx], binned_flux[min_idx], 
                     "r*", markersize=15, label=f"Min depth")
        axes[1].legend()
    
    plt.suptitle(f"{filename}  |  P = {period_days:.3f} days  |  Score: {transit_score:.2f}", 
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    
    safe_name = filename.replace(".npy", "").replace("/", "_")[:50]
    path = os.path.join(save_dir, f"phase_fold_{safe_name}_P{period_days:.2f}.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    
    return path


def main():
    print(f"\n{'='*60}")
    print(f"  PHASE FOLDING — Transit Candidate Verification")
    print(f"{'='*60}")
    print(f"  Input CSV    : {SCORES_CSV}")
    print(f"  Top N        : {TOP_N}")
    print(f"  Period range : {PERIOD_MIN}–{PERIOD_MAX} days")
    print(f"  Cadence      : {CADENCE_MIN} min")
    print(f"  Threshold    : transit_score > {TRANSIT_THRESH}")
    print(f"{'='*60}\n")
    
    # Load scores
    if not os.path.exists(SCORES_CSV):
        print(f"[ERROR] {SCORES_CSV} not found. Run anomaly_scoring.py first.")
        return
    
    top_df = load_scores_csv(SCORES_CSV)
    print(f"  Loaded {len(top_df)} top candidates\n")
    
    # Search directories for .npy files
    search_dirs = [
        "Datasets/Kepler_Processed",
        "Datasets/Real_Planets",
        "Datasets/Anomalies",
    ]
    
    results = []
    
    for idx, row in top_df.iterrows():
        filename = row["filepath"]
        rank = row["rank"]
        score = row["anomaly_score"]
        
        # Find file
        file_path = find_file_path(filename, search_dirs)
        if file_path is None:
            print(f"  [{rank:3d}] {filename} — FILE NOT FOUND, skipping")
            results.append({
                "filepath": filename,
                "rank": rank,
                "anomaly_score": score,
                "best_period_days": np.nan,
                "transit_score": np.nan,
                "is_planet_candidate": False,
                "error": "file_not_found"
            })
            continue
        
        # Load flux
        flux = np.load(file_path)
        
        # Compute Lomb-Scargle periods
        try:
            periods, powers = compute_lomb_scargle_periods(flux)
        except Exception as e:
            print(f"  [{rank:3d}] {filename} — Lomb-Scargle failed: {e}")
            results.append({
                "filepath": filename,
                "rank": rank,
                "anomaly_score": score,
                "best_period_days": np.nan,
                "transit_score": np.nan,
                "is_planet_candidate": False,
                "error": str(e)[:100]
            })
            continue
        
        # Test each candidate period
        best_score = 0.0
        best_period = np.nan
        
        for p, pwr in zip(periods, powers):
            phase, folded = phase_fold(flux, p)
            t_score = compute_transit_score(phase, folded)
            
            if t_score > best_score:
                best_score = t_score
                best_period = p
        
        is_candidate = best_score > TRANSIT_THRESH
        
        results.append({
            "filepath": filename,
            "rank": rank,
            "anomaly_score": score,
            "best_period_days": round(best_period, 4) if not np.isnan(best_period) else np.nan,
            "transit_score": round(best_score, 4),
            "is_planet_candidate": is_candidate,
            "error": ""
        })
        
        status = "★ PLANET CANDIDATE" if is_candidate else ""
        print(f"  [{rank:3d}] {filename}  |  P={best_period:.3f}d  |  Score={best_score:.2f}  {status}")
        
        # Plot if candidate
        if is_candidate:
            plot_phase_fold(flux, best_period, best_score, filename, PLOT_DIR, is_candidate)
    
    # Save results CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_CSV, index=False)
    
    # Summary
    n_candidates = results_df["is_planet_candidate"].sum()
    print(f"\n{'='*60}")
    print(f"  PHASE FOLDING COMPLETE")
    print(f"{'='*60}")
    print(f"  Analyzed       : {len(results)}")
    print(f"  Planet candidates: {n_candidates}")
    print(f"  Results CSV    : {OUTPUT_CSV}")
    print(f"  Plots dir      : {PLOT_DIR}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()