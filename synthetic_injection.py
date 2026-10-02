"""
=============================================================
Stage 3 v2: Synthetic Anomaly Injection — Real Planet Scale
Project: Anomaly-Aware Self-Supervised Contrastive Learning
         for Interpretable Cross-Survey Transient Detection
=============================================================

WHAT'S NEW IN v2:
  1. Transit depth range extended DOWN to 0.0005 (0.05%)
     → now covers Earth-like planet signals (Kepler-442, 452)
  2. Multiple transit injection — injects 1–8 periodic transits
     → model learns repeated dip pattern, not just single dip
  3. Added "micro-transit" category (Earth-sized planets specifically)
  4. Added "hot Jupiter" category (deep, frequent transits)
  5. N_PER_TYPE = 5000 (15,000 total anomalies)
=============================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import csv
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
PROCESSED_DIR = "Datasets/Kepler_Processed"
ANOMALY_DIR   = "Datasets/Anomalies"
PLOT_DIR      = "Datasets/Plots/Anomalies"
FIXED_LEN     = 4096
N_PER_TYPE    = 5000       # 5 types × 5000 = 25,000 total
PLOT_EXAMPLES = True
# ─────────────────────────────────────────

os.makedirs(ANOMALY_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,    exist_ok=True)
np.random.seed(42)


# ─────────────────────────────────────────
# ANOMALY TYPE 1: MICRO-TRANSIT
# Small Earth-like planets (0.01% – 0.5% depth)
# Multiple periodic dips
# ─────────────────────────────────────────

def inject_micro_transit(flux):
    """
    Inject realistic Earth-like planet transits.
    Very shallow (0.01–0.5%) repeated periodic dips.
    Covers: Kepler-442b, Kepler-452b, Kepler-22b type signals.
    """
    flux = flux.copy()

    depth    = np.random.uniform(0.0001, 0.005)   # 0.01% to 0.5%
    duration = np.random.randint(5, 40)             # narrow dip
    period   = np.random.randint(100, 600)          # long period

    # Inject multiple periodic transits
    position = np.random.randint(20, period)
    count = 0
    while position + duration < FIXED_LEN - 20:
        flux[position : position + duration] -= depth
        position += period
        count += 1

    return flux, {
        "type"    : "micro_transit",
        "depth"   : round(depth, 6),
        "duration": duration,
        "period"  : period,
        "n_transits": count
    }


# ─────────────────────────────────────────
# ANOMALY TYPE 2: HOT JUPITER TRANSIT
# Large planets (0.5% – 3% depth)
# Frequent short-period orbits
# ─────────────────────────────────────────

def inject_hot_jupiter(flux):
    """
    Inject hot Jupiter transits.
    Deep (0.5–3%) frequent periodic dips.
    Covers: Kepler-7b, Kepler-8b type signals.
    """
    flux = flux.copy()

    depth    = np.random.uniform(0.005, 0.03)     # 0.5% to 3%
    duration = np.random.randint(20, 100)           # moderate width
    period   = np.random.randint(30, 200)           # short period

    # Multiple transits — hot Jupiters transit frequently
    position = np.random.randint(10, period)
    count = 0
    while position + duration < FIXED_LEN - 10:
        flux[position : position + duration] -= depth
        position += period
        count += 1

    return flux, {
        "type"      : "hot_jupiter",
        "depth"     : round(depth, 5),
        "duration"  : duration,
        "period"    : period,
        "n_transits": count
    }


# ─────────────────────────────────────────
# ANOMALY TYPE 3: STELLAR FLARE (unchanged)
# ─────────────────────────────────────────

def inject_flare(flux):
    flux      = flux.copy()
    amplitude = np.random.uniform(0.05, 0.40)
    rise      = np.random.randint(2, 10)
    decay     = np.random.uniform(20, 80)
    position  = np.random.randint(100, FIXED_LEN - 200)
    flare     = np.zeros(FIXED_LEN)

    for j in range(rise):
        idx = position - rise + j
        if 0 <= idx < FIXED_LEN:
            flare[idx] = amplitude * (j / rise)
    for j in range(FIXED_LEN - position):
        idx = position + j
        if idx < FIXED_LEN:
            flare[idx] = amplitude * np.exp(-j / decay)

    flux += flare
    return flux, {
        "type"     : "flare",
        "amplitude": round(amplitude, 5),
        "rise"     : rise,
        "decay"    : round(decay, 2),
        "position" : position
    }


# ─────────────────────────────────────────
# ANOMALY TYPE 4: ECLIPSE (unchanged)
# ─────────────────────────────────────────

def inject_eclipse(flux):
    flux     = flux.copy()
    depth    = np.random.uniform(0.10, 0.35)
    duration = np.random.randint(80, 300)
    ingress  = np.random.randint(10, 40)
    position = np.random.randint(
                   100, max(101, FIXED_LEN - duration - 2*ingress - 100))
    eclipse  = np.zeros(FIXED_LEN)

    for j in range(ingress):
        idx = position + j
        if idx < FIXED_LEN:
            eclipse[idx] = -depth * (j / ingress)

    start_flat = position + ingress
    end_flat   = start_flat + duration
    for j in range(duration):
        idx = start_flat + j
        if idx < FIXED_LEN:
            eclipse[idx] = -depth

    for j in range(ingress):
        idx = end_flat + j
        if idx < FIXED_LEN:
            eclipse[idx] = -depth * (1 - j / ingress)

    flux += eclipse
    return flux, {
        "type"    : "eclipse",
        "depth"   : round(depth, 5),
        "duration": duration,
        "ingress" : ingress,
        "position": position
    }


# ─────────────────────────────────────────
# ANOMALY TYPE 5: MULTI-FLARE BURST
# Active star with multiple flares
# ─────────────────────────────────────────

def inject_multi_flare(flux):
    """
    Inject 2–5 flares at different positions.
    Models active flare stars — common in TESS data.
    """
    flux      = flux.copy()
    n_flares  = np.random.randint(2, 6)
    positions = np.random.choice(
        range(100, FIXED_LEN - 200), n_flares, replace=False
    )

    for pos in positions:
        amplitude = np.random.uniform(0.03, 0.25)
        rise      = np.random.randint(2, 8)
        decay     = np.random.uniform(15, 60)
        flare     = np.zeros(FIXED_LEN)

        for j in range(rise):
            idx = pos - rise + j
            if 0 <= idx < FIXED_LEN:
                flare[idx] = amplitude * (j / rise)
        for j in range(FIXED_LEN - pos):
            idx = pos + j
            if idx < FIXED_LEN:
                flare[idx] = amplitude * np.exp(-j / decay)

        flux += flare

    return flux, {
        "type"    : "multi_flare",
        "n_flares": n_flares,
    }


# ─────────────────────────────────────────
# PLOT HELPER
# ─────────────────────────────────────────

def save_anomaly_plot(flux_clean, flux_injected, meta, plot_dir):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].plot(flux_clean,    color="steelblue", linewidth=0.6)
    axes[0].set_title("Original clean light curve")
    axes[0].set_ylabel("Normalized flux")
    axes[0].axhline(0, color="red", linewidth=0.5,
                    linestyle="--", alpha=0.5)

    axes[1].plot(flux_injected, color="crimson", linewidth=0.6)
    axes[1].set_title(
        f"Injected: {meta['type'].upper()}  |  "
        + "  ".join([f"{k}={v}" for k, v in meta.items()
                     if k != 'type'])[:80]
    )
    axes[1].set_ylabel("Normalized flux")
    axes[1].set_xlabel("Timestep (0–2047)")
    axes[1].axhline(0, color="red", linewidth=0.5,
                    linestyle="--", alpha=0.5)

    plt.tight_layout()
    fname = f"example_{meta['type']}.png"
    plt.savefig(os.path.join(plot_dir, fname),
                dpi=100, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    clean_files = sorted([
        f for f in os.listdir(PROCESSED_DIR) if f.endswith(".npy")
    ])

    if not clean_files:
        print(f"[ERROR] No .npy files in {PROCESSED_DIR}")
        return

    generators = {
        "micro_transit": inject_micro_transit,
        "hot_jupiter"  : inject_hot_jupiter,
        "flare"        : inject_flare,
        "eclipse"      : inject_eclipse,
        "multi_flare"  : inject_multi_flare,
    }

    total_types = len(generators)
    total_anomalies = N_PER_TYPE * total_types

    print(f"\n{'='*55}")
    print(f"  SYNTHETIC ANOMALY INJECTION v2")
    print(f"{'='*55}")
    print(f"  Clean curves   : {len(clean_files):,}")
    print(f"  Types          : {total_types}")
    print(f"    micro_transit  — Earth-like planet (0.01–0.5% depth)")
    print(f"    hot_jupiter    — Hot Jupiter (0.5–3% depth, periodic)")
    print(f"    flare          — Single stellar flare")
    print(f"    eclipse        — Eclipsing binary (10–35% depth)")
    print(f"    multi_flare    — 2–5 flare burst")
    print(f"  Per type       : {N_PER_TYPE:,}")
    print(f"  Total anomalies: {total_anomalies:,}")
    print(f"  Output dir     : {ANOMALY_DIR}")
    print(f"{'='*55}\n")

    total_saved = 0
    metadata    = []

    # Clear old anomaly files first
    old_files = [f for f in os.listdir(ANOMALY_DIR)
                 if f.endswith(".npy")]
    if old_files:
        print(f"  Removing {len(old_files):,} old anomaly files...")
        for f in old_files:
            os.remove(os.path.join(ANOMALY_DIR, f))

    counter = 0
    for anom_type, gen_fn in generators.items():
        print(f"  Injecting {N_PER_TYPE:,} × {anom_type.upper()}...")
        plot_saved = False

        for i in range(N_PER_TYPE):
            host_file  = np.random.choice(clean_files)
            flux_clean = np.load(os.path.join(PROCESSED_DIR, host_file))

            try:
                flux_injected, meta = gen_fn(flux_clean)
            except Exception as e:
                continue

            meta["host_file"] = host_file

            out_name = f"{anom_type}_{counter:05d}.npy"
            np.save(os.path.join(ANOMALY_DIR, out_name), flux_injected)
            metadata.append(meta)
            total_saved += 1
            counter     += 1

            if PLOT_EXAMPLES and not plot_saved:
                save_anomaly_plot(flux_clean, flux_injected,
                                  meta, PLOT_DIR)
                plot_saved = True

        print(f"    ✓ {N_PER_TYPE:,} {anom_type} curves saved")

    # Save metadata
    meta_path = os.path.join(ANOMALY_DIR, "injection_metadata.csv")
    keys = ["type", "host_file", "depth", "duration", "period",
            "n_transits", "amplitude", "rise", "decay",
            "ingress", "n_flares"]
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metadata)

    anomaly_files = [f for f in os.listdir(ANOMALY_DIR)
                     if f.endswith(".npy")]

    print(f"\n{'='*55}")
    print(f"  INJECTION v2 COMPLETE")
    print(f"{'='*55}")
    print(f"  Total anomaly files : {len(anomaly_files):,}")
    print(f"  Ratio (clean:anom)  : "
          f"{len(clean_files)//max(len(anomaly_files),1)}:1")
    print(f"\n  Next step:")
    print(f"    python train_large.py   ← retrain with new anomalies")
    print(f"    python anomaly_scoring.py")
    print(f"    python real_planet_test.py")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()