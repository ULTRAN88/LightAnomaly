import numpy as np
from scipy.interpolate import interp1d
from astropy.io import fits
import io

FIXED_LEN = 4096
MIN_POINTS = 200


def preprocess_fits_bytes(file_bytes: bytes) -> np.ndarray:
    """Accept raw .fits file bytes, return normalized (4096,) float32 array or raise ValueError."""
    try:
        with fits.open(io.BytesIO(file_bytes), memmap=False) as hdul:
            data = hdul[1].data
            time = data["TIME"].astype(np.float64)
            # Handle both PDCSAP_FLUX and PDCSAP FLUX (space)
            flux_col = "PDCSAP_FLUX" if "PDCSAP_FLUX" in data.names else "PDCSAP FLUX"
            flux = data[flux_col].astype(np.float64)
            col_names = data.names
            # Handle both SAP_QUALITY and QUALITY
            if "SAP_QUALITY" in col_names:
                quality = data["SAP_QUALITY"].astype(np.int32)
            elif "QUALITY" in col_names:
                quality = data["QUALITY"].astype(np.int32)
            else:
                quality = np.zeros(len(time), dtype=np.int32)
    except Exception as e:
        raise ValueError(f"Failed to parse FITS file: {e}")

    # Quality filter
    mask = (quality == 0)
    time = time[mask]
    flux = flux[mask]

    # Remove NaN
    nan_mask = np.isfinite(time) & np.isfinite(flux)
    time = time[nan_mask]
    flux = flux[nan_mask]

    if len(flux) < MIN_POINTS:
        raise ValueError(f"Array too short after filtering: {len(flux)} points")

    # Sort by time
    sort_idx = np.argsort(time)
    time = time[sort_idx]
    flux = flux[sort_idx]

    # Median normalize
    median = np.median(flux)
    if median == 0 or np.isnan(median):
        raise ValueError("Invalid median flux")
    flux_norm = (flux - median) / median

    # Interpolate to fixed length
    if len(flux_norm) != FIXED_LEN:
        time_new = np.linspace(time[0], time[-1], FIXED_LEN)
        interp_fn = interp1d(time, flux_norm, kind="linear", bounds_error=False, fill_value=0.0)
        flux_norm = interp_fn(time_new)

    return flux_norm.astype(np.float32)


def preprocess_npy_bytes(file_bytes: bytes) -> np.ndarray:
    """Accept raw .npy file bytes, return normalized (4096,) float32 array or raise ValueError."""
    arr = np.load(io.BytesIO(file_bytes))
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")
    if len(arr) < MIN_POINTS:
        raise ValueError(f"Array too short: {len(arr)} points")
    if len(arr) != FIXED_LEN:
        x_old = np.linspace(0, 1, len(arr))
        x_new = np.linspace(0, 1, FIXED_LEN)
        arr = interp1d(x_old, arr, kind="linear")(x_new).astype(np.float32)
    return arr.astype(np.float32)


def preprocess_csv_bytes(file_bytes: bytes) -> np.ndarray:
    """Accept raw .csv bytes with TIME and FLUX columns, return normalized (4096,) float32 array."""
    import pandas as pd
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), comment="#", skip_blank_lines=True)
    except Exception:
        df = pd.read_csv(io.BytesIO(file_bytes), skip_blank_lines=True)
    df.dropna(how="all", inplace=True)
    df.columns = [c.strip().upper() for c in df.columns]
    time_col = next((c for c in df.columns if "TIME" in c), None)
    flux_col = next((c for c in df.columns if "PDCSAP" in c or c == "FLUX"), None)
    quality_col = next((c for c in df.columns if "QUALITY" in c), None)

    if time_col is None or flux_col is None:
        raise ValueError("CSV must contain TIME and FLUX/PDCSAP columns")

    time = pd.to_numeric(df[time_col], errors="coerce").values.astype(np.float64)
    flux = pd.to_numeric(df[flux_col], errors="coerce").values.astype(np.float64)
    quality = (pd.to_numeric(df[quality_col], errors="coerce").values.astype(np.int32)
               if quality_col else np.zeros(len(time), dtype=np.int32))

    # Quality filter
    mask = (quality == 0)
    time = time[mask]
    flux = flux[mask]

    # Remove NaN
    nan_mask = np.isfinite(time) & np.isfinite(flux)
    time = time[nan_mask]
    flux = flux[nan_mask]

    if len(flux) < MIN_POINTS:
        raise ValueError(f"Array too short after filtering: {len(flux)} points")

    # Sort by time
    sort_idx = np.argsort(time)
    time = time[sort_idx]
    flux = flux[sort_idx]

    # Median normalize
    median = np.median(flux)
    if median == 0 or np.isnan(median):
        raise ValueError("Invalid median flux")
    flux_norm = (flux - median) / median

    # Interpolate to fixed length
    if len(flux_norm) != FIXED_LEN:
        time_new = np.linspace(time[0], time[-1], FIXED_LEN)
        interp_fn = interp1d(time, flux_norm, kind="linear", bounds_error=False, fill_value=0.0)
        flux_norm = interp_fn(time_new)

    return flux_norm.astype(np.float32)


def preprocess_file(filename: str, file_bytes: bytes) -> np.ndarray:
    """Route to correct preprocessor based on file extension."""
    ext = filename.lower().split(".")[-1]
    if ext in ("fits", "fit"):
        return preprocess_fits_bytes(file_bytes)
    elif ext == "npy":
        return preprocess_npy_bytes(file_bytes)
    elif ext == "csv":
        return preprocess_csv_bytes(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {ext}")