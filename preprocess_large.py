"""
=============================================================
Stage 2 (Large Scale): Preprocessing — Kepler Curves to 4096 pts
Project: LightAnomaly v2 — Self-Supervised Astronomical Light Curve Anomaly Detection
=============================================================

WHAT'S DIFFERENT FROM v1:
  - FIXED_LEN = 4096 (was 2048)
  - NUM_WORKERS = 13 cores
  - Handles both PDCSAP_FLUX and PDCSAP FLUX column names
  - Handles both SAP_QUALITY and QUALITY column names
  - Resume-safe: skips already-processed files
  - Progress print every 1000 files
  - Single channel output: shape (4096,) per .npy file

RUN:
  python preprocess_large.py

  To use a specific number of cores:
  python preprocess_large.py --cores 8
=============================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import multiprocessing as mp
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
INPUT_DIR    = "Datasets/Kepler_Raw"       # 165,000 FITS files
OUTPUT_DIR   = "Datasets/Kepler_Processed" # cleaned .npy files at 4096 pts
PLOT_DIR     = "Datasets/Plots"
FIXED_LEN    = 4096
MIN_POINTS   = 200
BATCH_SIZE   = 1000                        # process in batches
PLOT_COUNT   = 10                          # sample plots to save
NUM_WORKERS  = 13                          # 13 cores
# ─────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,   exist_ok=True)


# ─────────────────────────────────────────
# READ FUNCTIONS
# ─────────────────────────────────────────

def read_fits(filepath):
    try:
        with fits.open(filepath, memmap=True) as hdul:
            data    = hdul[1].data
            time    = data["TIME"].astype(np.float64)
            # Handle both PDCSAP_FLUX and PDCSAP FLUX (space)
            flux_col = "PDCSAP_FLUX" if "PDCSAP_FLUX" in data.names else "PDCSAP FLUX"
            flux    = data[flux_col].astype(np.float64)
            col_names = data.names
            # Handle both SAP_QUALITY and QUALITY
            if "SAP_QUALITY" in col_names:
                quality = data["SAP_QUALITY"].astype(np.int32)
            elif "QUALITY" in col_names:
                quality = data["QUALITY"].astype(np.int32)
            else:
                quality = np.zeros(len(time), dtype=np.int32)
            return time, flux, quality
    except Exception as e:
        return None, None, None


def read_csv(filepath):
    try:
        try:
            df = pd.read_csv(filepath, comment="#", skip_blank_lines=True)
        except Exception:
            df = pd.read_csv(filepath, skip_blank_lines=True)
        df.dropna(how="all", inplace=True)
        df.columns = [c.strip().upper() for c in df.columns]
        time_col    = next((c for c in df.columns if "TIME"   in c), None)
        # Handle both PDCSAP_FLUX and PDCSAP FLUX
        flux_col    = next((c for c in df.columns if "PDCSAP" in c
                            or c == "FLUX"), None)
        quality_col = next((c for c in df.columns if "QUALITY" in c), None)
        if time_col is None or flux_col is None:
            return None, None, None
        time    = pd.to_numeric(df[time_col],  errors="coerce").values.astype(np.float64)
        flux    = pd.to_numeric(df[flux_col],  errors="coerce").values.astype(np.float64)
        quality = (pd.to_numeric(df[quality_col], errors="coerce")
                   .values.astype(np.int32)
                   if quality_col
                   else np.zeros(len(time), dtype=np.int32))
        return time, flux, quality
    except Exception:
        return None, None, None


# ─────────────────────────────────────────
# PREPROCESS ONE FILE
# ─────────────────────────────────────────

def preprocess(time, flux, quality,
               fixed_len=FIXED_LEN, min_points=MIN_POINTS):
    mask     = (quality == 0)
    time     = time[mask];  flux = flux[mask]
    nan_mask = np.isfinite(time) & np.isfinite(flux)
    time     = time[nan_mask]; flux = flux[nan_mask]
    if len(flux) < min_points:
        return None
    sort_idx = np.argsort(time)
    time     = time[sort_idx]; flux = flux[sort_idx]
    median   = np.median(flux)
    if median == 0 or np.isnan(median):
        return None
    flux_norm  = (flux - median) / median
    time_new   = np.linspace(time[0], time[-1], fixed_len)
    interp_fn  = interp1d(time, flux_norm, kind="linear",
                          bounds_error=False, fill_value=0.0)
    return interp_fn(time_new).astype(np.float32)


# ─────────────────────────────────────────
# WORKER FUNCTION (runs in separate process)
# ─────────────────────────────────────────

def process_one_file(args):
    """
    Process a single file. Called by each parallel worker.
    Returns (out_path, status) where status is one of:
      'saved', 'skipped', 'failed', 'exists'
    """
    fpath, output_dir = args
    fname    = os.path.basename(fpath)
    stem     = os.path.splitext(fname)[0]
    out_path = os.path.join(output_dir, stem + ".npy")

    # Skip if already processed (safe to resume)
    if os.path.exists(out_path):
        return out_path, "exists"

    # Read
    ext = os.path.splitext(fname)[1].lower()
    if ext in (".fits", ".fit"):
        time, flux, quality = read_fits(fpath)
    elif ext == ".csv":
        time, flux, quality = read_csv(fpath)
    else:
        return out_path, "failed"

    if time is None:
        return out_path, "failed"

    # Preprocess
    flux_clean = preprocess(time, flux, quality)
    if flux_clean is None:
        return out_path, "skipped"

    # Save
    np.save(out_path, flux_clean)
    return out_path, "saved"


# ─────────────────────────────────────────
# BATCH PROCESSOR
# ─────────────────────────────────────────

def process_batch(batch, n_cores, output_dir):
    """Process one batch of files using multiprocessing pool."""
    args = [(fpath, output_dir) for fpath in batch]

    with mp.Pool(processes=n_cores) as pool:
        results = pool.map(process_one_file, args)

    saved   = sum(1 for _, s in results if s == "saved")
    skipped = sum(1 for _, s in results if s == "skipped")
    failed  = sum(1 for _, s in results if s == "failed")
    exists  = sum(1 for _, s in results if s == "exists")

    return saved, skipped, failed, exists


# ─────────────────────────────────────────
# SAMPLE PLOT
# ─────────────────────────────────────────

def save_sample_plots(output_dir, plot_dir, n=10):
    """Save a grid of n random processed light curves."""
    files = [f for f in os.listdir(output_dir) if f.endswith(".npy")]
    if not files:
        return
    import random
    sample = random.sample(files, min(n, len(files)))

    fig, axes = plt.subplots(2, 5, figsize=(20, 6))
    fig.suptitle(f"Sample Preprocessed Kepler Light Curves (n={len(files):,} total)",
                 fontsize=13, fontweight="bold")

    for ax, fname in zip(axes.flatten(), sample):
        arr = np.load(os.path.join(output_dir, fname))
        ax.plot(arr, linewidth=0.5, color="steelblue")
        ax.set_title(fname[:25], fontsize=7)
        ax.axhline(0, color="red", linewidth=0.4, linestyle="--", alpha=0.5)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    path = os.path.join(plot_dir, "sample_processed_curves.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Sample plot saved → {path}")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int,
                        default=NUM_WORKERS,
                        help="Number of CPU cores to use")
    parser.add_argument("--input",  default=INPUT_DIR)
    parser.add_argument("--output", default=OUTPUT_DIR)
    args = parser.parse_args()

    n_cores    = args.cores
    input_dir  = args.input
    output_dir = args.output

    os.makedirs(output_dir, exist_ok=True)

    # Collect all files
    all_files = sorted([
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith((".fits", ".fit", ".csv"))
    ])

    total = len(all_files)

    print(f"\n{'='*60}")
    print(f"  LARGE-SCALE KEPLER PREPROCESSING (v2: 4096 pts)")
    print(f"{'='*60}")
    print(f"  Input dir    : {input_dir}")
    print(f"  Output dir   : {output_dir}")
    print(f"  Total files  : {total:,}")
    print(f"  CPU cores    : {n_cores}")
    print(f"  Batch size   : {BATCH_SIZE:,}")
    print(f"  Fixed length : {FIXED_LEN} points")
    print(f"{'='*60}\n")

    if total == 0:
        print(f"[ERROR] No files found in {input_dir}")
        return

    # Split into batches
    batches = [
        all_files[i : i + BATCH_SIZE]
        for i in range(0, total, BATCH_SIZE)
    ]

    total_saved   = 0
    total_skipped = 0
    total_failed  = 0
    total_exists  = 0
    start_time    = time.time()

    for batch_idx, batch in enumerate(batches):
        batch_start = time.time()
        batch_num   = batch_idx + 1
        files_done  = batch_idx * BATCH_SIZE

        # Time estimate
        if batch_idx > 0:
            elapsed      = time.time() - start_time
            rate         = files_done / elapsed
            remaining    = (total - files_done) / rate
            eta_min      = remaining / 60
            eta_str      = f"  ETA: {eta_min:.1f} min"
        else:
            eta_str = "  ETA: calculating..."

        print(f"  Batch {batch_num:>4}/{len(batches)}  "
              f"[{files_done:>7,}/{total:,} files]{eta_str}")

        saved, skipped, failed, exists = process_batch(
            batch, n_cores, output_dir
        )

        total_saved   += saved
        total_skipped += skipped
        total_failed  += failed
        total_exists  += exists

        batch_time = time.time() - batch_start
        print(f"           ✓ saved={saved}  "
              f"↷ skipped={skipped}  "
              f"✗ failed={failed}  "
              f"→ exists={exists}  "
              f"({batch_time:.1f}s)")

        # Progress print every 1000 files (approximately every batch)
        if batch_idx % 1 == 0:  # Every batch since batch_size=1000
            pass  # Already printing per batch

    total_time = time.time() - start_time

    # Save sample plots
    print(f"\n  Saving sample plots...")
    save_sample_plots(output_dir, PLOT_DIR, n=10)

    # Final stats
    processed_files = [
        f for f in os.listdir(output_dir) if f.endswith(".npy")
    ]

    print(f"\n{'='*60}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"  Total files      : {total:,}")
    print(f"  ✓ Saved          : {total_saved:,}")
    print(f"  ↷ Skipped        : {total_skipped:,}")
    print(f"  ✗ Failed         : {total_failed:,}")
    print(f"  → Already existed: {total_exists:,}")
    print(f"  Total .npy files : {len(processed_files):,}")
    print(f"  Total time       : {total_time/60:.1f} minutes")
    print(f"  Speed            : {total/total_time:.0f} files/second")
    print(f"\n  Output dir       : {output_dir}/")
    print(f"\n  Next step → run: python extract_real_planets.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()