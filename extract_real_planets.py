"""
extract_real_planets_fast.py
==============================================
LightAnomaly v2 - Fast confirmed Kepler host extractor

Purpose
-------
Extract a target number of UNIQUE Kepler host stars that have at least one
confirmed planet according to the NASA Exoplanet Archive.

The script is optimized for a short research deadline:

1. Query the NASA Exoplanet Archive using a simple ADQL query (no GROUP BY,
   COUNT, or LIMIT syntax that can trigger TAP parser errors).
2. Deduplicate host stars locally by KEPLER/KIC ID.
3. Prefer already-preprocessed files in Datasets/Kepler_Processed/ because
   copying them is essentially instantaneous.
4. Skip files already present in Datasets/Real_Planets/.
5. Download missing targets with Lightkurve using a small thread pool.
6. Resume safely if interrupted.
7. Save metadata and a detailed CSV log.

IMPORTANT SCIENTIFIC TERMINOLOGY
--------------------------------
The output consists of UNIQUE HOST STARS, not individual planets.
One Kepler host may contain multiple confirmed planets.

Example
-------
From project root:

    python extract_real_planets_fast.py --target 1000 --workers 6

Recommended with a 3-hour deadline:

    python extract_real_planets_fast.py --target 1000 --workers 6

If your internet connection is unstable, use fewer workers, e.g. 3 or 4.

Requirements
------------
    pip install requests pandas numpy scipy lightkurve
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")

try:
    import lightkurve as lk
except ImportError:
    print("[ERROR] lightkurve is not installed.")
    print("        Install with: pip install lightkurve")
    sys.exit(1)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
ARCHIVE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

DEFAULT_PROCESSED_DIR = Path("Datasets/Kepler_Processed")
DEFAULT_REAL_DIR = Path("Datasets/Real_Planets")
DEFAULT_RESULTS_DIR = Path("Results")

FIXED_LEN = 4096
MIN_POINTS = 200
REQUEST_TIMEOUT = 120

# A small session pool is useful for repeated archive requests and is safe for
# this one metadata request. Lightkurve manages its own remote connections.
_ARCHIVE_SESSION = requests.Session()
_ARCHIVE_SESSION.headers.update(
    {
        "User-Agent": "LightAnomaly-v2-research/1.0",
        "Accept": "text/csv,text/plain,*/*",
    }
)

# Console printing from multiple workers is protected so messages do not mix.
_PRINT_LOCK = threading.Lock()


def log(message: str) -> None:
    with _PRINT_LOCK:
        print(message, flush=True)


# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------

def preprocess_lightcurve(
    time_values: np.ndarray,
    flux: np.ndarray,
    quality: np.ndarray,
    fixed_len: int = FIXED_LEN,
    min_points: int = MIN_POINTS,
) -> Optional[np.ndarray]:
    """Apply the same basic preprocessing used by the existing project."""

    try:
        time_values = np.asarray(time_values, dtype=np.float64)
        flux = np.asarray(flux, dtype=np.float64)
        quality = np.asarray(quality, dtype=np.int32)

        if not (len(time_values) == len(flux) == len(quality)):
            return None

        # Quality filtering.
        mask = quality == 0
        time_values = time_values[mask]
        flux = flux[mask]

        # Remove NaN / inf values.
        finite = np.isfinite(time_values) & np.isfinite(flux)
        time_values = time_values[finite]
        flux = flux[finite]

        if len(flux) < min_points:
            return None

        # Sort chronologically.
        order = np.argsort(time_values)
        time_values = time_values[order]
        flux = flux[order]

        # Remove duplicate timestamps before interpolation.
        unique_time, unique_idx = np.unique(time_values, return_index=True)
        time_values = unique_time
        flux = flux[unique_idx]

        if len(flux) < min_points:
            return None

        median = float(np.median(flux))
        if not np.isfinite(median) or median == 0.0:
            return None

        flux_norm = (flux - median) / median

        # The neural model expects exactly fixed_len samples. We keep the
        # original time axis only for this representation step; downstream
        # astrophysical period searches should use the original timestamps.
        time_new = np.linspace(
            float(time_values[0]),
            float(time_values[-1]),
            fixed_len,
        )

        interpolator = interp1d(
            time_values,
            flux_norm,
            kind="linear",
            bounds_error=False,
            fill_value=0.0,
            assume_sorted=True,
        )

        result = interpolator(time_new).astype(np.float32)

        if not np.all(np.isfinite(result)):
            return None

        return result

    except Exception:
        return None


def preprocess_from_lightkurve(
    lc,
    fixed_len: int = FIXED_LEN,
    min_points: int = MIN_POINTS,
) -> Optional[np.ndarray]:
    """Convert a LightCurve into the model's fixed-length representation."""

    try:
        time_values = np.asarray(lc.time.value, dtype=np.float64)
        flux = np.asarray(lc.flux.value, dtype=np.float64)

        if hasattr(lc, "quality") and lc.quality is not None:
            quality = np.asarray(lc.quality.value, dtype=np.int32)
        else:
            quality = np.zeros(len(time_values), dtype=np.int32)

        return preprocess_lightcurve(
            time_values,
            flux,
            quality,
            fixed_len=fixed_len,
            min_points=min_points,
        )
    except Exception:
        return None


# -----------------------------------------------------------------------------
# NASA Exoplanet Archive
# -----------------------------------------------------------------------------

def fetch_confirmed_hosts(target: int) -> pd.DataFrame:
    """
    Fetch UNIQUE Kepler host stars with confirmed planets.

    We intentionally avoid the previous query pattern:

        GROUP BY kepid
        ORDER BY count(*)
        LIMIT 1000

    because LIMIT caused the reported HTTP 400 on the TAP endpoint.

    Instead we request the confirmed rows and deduplicate KEPLER IDs locally.
    The cumulative table is small enough for this metadata-only operation.
    """

    query = """
        SELECT kepid, kepoi_name, koi_disposition
        FROM cumulative
        WHERE koi_disposition = 'CONFIRMED'
          AND kepid IS NOT NULL
        ORDER BY kepid
    """.strip()

    log(f"[1/4] Querying NASA Exoplanet Archive for {target:,} unique confirmed hosts...")

    try:
        response = _ARCHIVE_SESSION.get(
            ARCHIVE_URL,
            params={"query": query, "format": "csv"},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "NASA Exoplanet Archive request failed. "
            "Check your internet connection and try again."
        ) from exc

    if not response.ok:
        raise RuntimeError(
            "NASA Exoplanet Archive returned HTTP "
            f"{response.status_code}.\n\n"
            f"Response:\n{response.text[:3000]}"
        )

    try:
        df = pd.read_csv(StringIO(response.text), comment="#")
    except Exception as exc:
        raise RuntimeError(
            "Could not parse NASA Exoplanet Archive CSV response.\n"
            f"First 1000 characters:\n{response.text[:1000]}"
        ) from exc

    df.columns = [str(c).strip().lower() for c in df.columns]

    required = {"kepid", "koi_disposition"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"NASA response is missing columns: {sorted(missing)}. "
            f"Returned columns: {df.columns.tolist()}"
        )

    df["kepid"] = pd.to_numeric(df["kepid"], errors="coerce")
    df = df.dropna(subset=["kepid"]).copy()
    df["kepid"] = df["kepid"].astype(np.int64)

    # The server has already restricted this to CONFIRMED. Recheck locally.
    df["koi_disposition"] = df["koi_disposition"].astype(str).str.upper().str.strip()
    df = df[df["koi_disposition"] == "CONFIRMED"].copy()

    # A star can host multiple confirmed planets, so multiple rows can have
    # the same KEPLER ID. We need unique host stars for the benchmark.
    df = df.drop_duplicates(subset=["kepid"], keep="first")
    df = df.sort_values("kepid").head(int(target)).reset_index(drop=True)

    if len(df) < target:
        log(
            f"      WARNING: requested {target:,} unique hosts, "
            f"but only {len(df):,} were returned."
        )

    df.insert(0, "selection_rank", np.arange(1, len(df) + 1))
    df["kic_id"] = df["kepid"].map(lambda x: f"KIC_{int(x)}")

    log(f"      Found {len(df):,} unique confirmed Kepler host stars.")
    return df


# -----------------------------------------------------------------------------
# One-target worker
# -----------------------------------------------------------------------------

def process_one_host(
    row: dict,
    processed_dir: Path,
    real_dir: Path,
) -> dict:
    """Process one confirmed Kepler host. Designed to run in a worker thread."""

    kepid = int(row["kepid"])
    kic_name = f"KIC_{kepid}"
    out_path = real_dir / f"{kic_name}.npy"
    processed_path = processed_dir / f"{kic_name}.npy"

    # 1) Resume: output already exists.
    if out_path.exists() and out_path.stat().st_size > 0:
        return {
            "kic_id": kic_name,
            "kepid": kepid,
            "status": "SKIPPED_EXISTING",
            "source": "real_planets",
            "path": str(out_path),
            "error": "",
        }

    # 2) Fast path: the same preprocessed signal already exists.
    if processed_path.exists() and processed_path.stat().st_size > 0:
        try:
            shutil.copy2(processed_path, out_path)
            return {
                "kic_id": kic_name,
                "kepid": kepid,
                "status": "COPIED_FROM_PROCESSED",
                "source": "Kepler_Processed",
                "path": str(out_path),
                "error": "",
            }
        except Exception as exc:
            # Fall through to remote download.
            copy_error = str(exc)
        else:
            copy_error = ""
    else:
        copy_error = ""

    # 3) Slow path: fetch via Lightkurve.
    try:
        search = lk.search_lightcurve(
            f"KIC {kepid}",
            mission="Kepler",
            author="Kepler",
            cadence="long",
        )

        if search is None or len(search) == 0:
            return {
                "kic_id": kic_name,
                "kepid": kepid,
                "status": "FAILED_NO_DATA",
                "source": "lightkurve",
                "path": "",
                "error": "No Kepler long-cadence light curve found",
            }

        # Download all available quarters and stitch them together.
        collection = search.download_all()
        if collection is None or len(collection) == 0:
            return {
                "kic_id": kic_name,
                "kepid": kepid,
                "status": "FAILED_DOWNLOAD_EMPTY",
                "source": "lightkurve",
                "path": "",
                "error": "download_all returned no light curves",
            }

        lc = collection.stitch()
        fixed = preprocess_from_lightkurve(lc)

        if fixed is None:
            return {
                "kic_id": kic_name,
                "kepid": kepid,
                "status": "FAILED_PREPROCESS",
                "source": "lightkurve",
                "path": "",
                "error": "Preprocessing produced no valid 4096-point signal",
            }

        # Atomic-ish save: write temp then replace.
        tmp_path = real_dir / f"{kic_name}.tmp.npy"
        np.save(tmp_path, fixed)
        os.replace(tmp_path, out_path)

        return {
            "kic_id": kic_name,
            "kepid": kepid,
            "status": "DOWNLOADED",
            "source": "lightkurve",
            "path": str(out_path),
            "error": "" if not copy_error else f"copy_failed_before_download: {copy_error}",
        }

    except Exception as exc:
        return {
            "kic_id": kic_name,
            "kepid": kepid,
            "status": "FAILED_DOWNLOAD",
            "source": "lightkurve",
            "path": "",
            "error": str(exc)[:500],
        }


# -----------------------------------------------------------------------------
# Utility / output
# -----------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of dictionaries to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast extraction of confirmed Kepler planet-host stars."
    )
    parser.add_argument(
        "--target",
        type=int,
        default=1000,
        help="Number of UNIQUE confirmed Kepler host stars to select (default: 1000).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel Lightkurve downloads for missing local files (default: 6).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help=f"Existing processed light curves (default: {DEFAULT_PROCESSED_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REAL_DIR,
        help=f"Output directory (default: {DEFAULT_REAL_DIR}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Results directory (default: {DEFAULT_RESULTS_DIR}).",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.target <= 0:
        raise SystemExit("--target must be > 0")
    if args.workers <= 0:
        raise SystemExit("--workers must be > 0")

    processed_dir = Path(args.processed_dir)
    real_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir)

    real_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print("  LIGHTANOMALY — FAST CONFIRMED KEPLER HOST EXTRACTOR")
    print("=" * 72)
    print(f"  Target UNIQUE hosts : {args.target:,}")
    print(f"  Workers             : {args.workers}")
    print(f"  Processed directory : {processed_dir}")
    print(f"  Output directory    : {real_dir}")
    print(f"  Results directory   : {results_dir}")
    print(f"  Model signal length : {FIXED_LEN}")
    print("=" * 72 + "\n")

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 1: NASA metadata
    # ------------------------------------------------------------------
    try:
        hosts = fetch_confirmed_hosts(args.target)
    except Exception as exc:
        print("[ERROR] Failed to obtain confirmed host list:")
        print(f"        {exc}")
        sys.exit(2)

    metadata_path = results_dir / "confirmed_kepler_hosts_1000_metadata.csv"
    hosts.to_csv(metadata_path, index=False)
    print(f"      Metadata saved: {metadata_path}")

    # ------------------------------------------------------------------
    # Step 2: Separate instant local copies from remote downloads.
    # ------------------------------------------------------------------
    print("[2/4] Checking local processed files and existing outputs...")

    rows = [r for r in hosts.to_dict(orient="records")]
    results: list[dict] = []
    pending: list[dict] = []

    local_existing = 0
    local_copied = 0

    for row in rows:
        kepid = int(row["kepid"])
        kic_name = f"KIC_{kepid}"
        out_path = real_dir / f"{kic_name}.npy"
        processed_path = processed_dir / f"{kic_name}.npy"

        if out_path.exists() and out_path.stat().st_size > 0:
            local_existing += 1
            results.append(
                {
                    "kic_id": kic_name,
                    "kepid": kepid,
                    "status": "SKIPPED_EXISTING",
                    "source": "real_planets",
                    "path": str(out_path),
                    "error": "",
                }
            )
            continue

        if processed_path.exists() and processed_path.stat().st_size > 0:
            try:
                shutil.copy2(processed_path, out_path)
                local_copied += 1
                results.append(
                    {
                        "kic_id": kic_name,
                        "kepid": kepid,
                        "status": "COPIED_FROM_PROCESSED",
                        "source": "Kepler_Processed",
                        "path": str(out_path),
                        "error": "",
                    }
                )
            except Exception as exc:
                # Put into remote queue if the local copy failed.
                pending.append(row)
            continue

        pending.append(row)

    print(
        f"      Existing outputs : {local_existing:,}\n"
        f"      Local copies     : {local_copied:,}\n"
        f"      Need download    : {len(pending):,}"
    )

    # ------------------------------------------------------------------
    # Step 3: Parallel remote download for missing hosts.
    # ------------------------------------------------------------------
    if pending:
        print(
            f"[3/4] Downloading {len(pending):,} missing hosts "
            f"with {args.workers} workers..."
        )

        completed_remote = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_one_host,
                    row,
                    processed_dir,
                    real_dir,
                ): row
                for row in pending
            }

            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                completed_remote += 1

                if completed_remote % 10 == 0 or completed_remote == len(pending):
                    ok_now = sum(
                        1
                        for r in results
                        if r["status"] in {
                            "SKIPPED_EXISTING",
                            "COPIED_FROM_PROCESSED",
                            "DOWNLOADED",
                        }
                    )
                    failed_now = sum(
                        1
                        for r in results
                        if r["status"].startswith("FAILED")
                    )
                    print(
                        f"      Remote {completed_remote:,}/{len(pending):,} | "
                        f"success total: {ok_now:,} | failed: {failed_now:,}",
                        flush=True,
                    )
    else:
        print("[3/4] No remote downloads required — all targets are local.")

    # ------------------------------------------------------------------
    # Step 4: Save logs and final metadata.
    # ------------------------------------------------------------------
    print("[4/4] Saving extraction logs...")

    # Deterministic ordering by KIC ID.
    results.sort(key=lambda r: int(r["kepid"]))

    log_csv = results_dir / "confirmed_kepler_hosts_1000_log.csv"
    write_csv(log_csv, results)

    # Keep a simple text summary for quick inspection.
    status_counts = pd.Series([r["status"] for r in results]).value_counts().to_dict()
    successful = sum(
        1
        for r in results
        if r["status"] in {
            "SKIPPED_EXISTING",
            "COPIED_FROM_PROCESSED",
            "DOWNLOADED",
        }
    )
    failed = len(results) - successful

    elapsed = time.perf_counter() - t0

    summary_path = results_dir / "confirmed_kepler_hosts_1000_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("LightAnomaly confirmed Kepler host extraction summary\n")
        f.write("====================================================\n")
        f.write(f"Target unique hosts: {args.target}\n")
        f.write(f"Rows processed: {len(results)}\n")
        f.write(f"Successful/local: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Elapsed seconds: {elapsed:.2f}\n")
        f.write("\nStatus counts:\n")
        for key, value in sorted(status_counts.items()):
            f.write(f"  {key}: {value}\n")
        f.write("\nOutput directory:\n")
        f.write(f"  {real_dir.resolve()}\n")

    print("\n" + "=" * 72)
    print("  EXTRACTION COMPLETE")
    print("=" * 72)
    print(f"  Unique host targets : {len(hosts):,}")
    print(f"  Successful/local    : {successful:,}")
    print(f"  Failed              : {failed:,}")
    print(f"  Elapsed             : {elapsed / 60.0:.1f} minutes")
    print(f"  Output              : {real_dir.resolve()}")
    print(f"  Metadata CSV        : {metadata_path}")
    print(f"  Log CSV             : {log_csv}")
    print(f"  Summary             : {summary_path}")
    print("=" * 72)

    if successful < args.target:
        print(
            "\n[WARNING] Fewer than the requested number of host files are available."
        )
        print(
            "         The metadata list still contains the selected confirmed hosts;"
        )
        print(
            "         rerun this same command later to resume failed downloads."
        )


if __name__ == "__main__":
    main()