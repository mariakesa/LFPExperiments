"""
pipeline.py

Master streaming pipeline for Allen Neuropixels LFP natural-scenes bandpower.

This script:
------------
1. Reads Allen ecephys metadata from the manifest.
2. Finds all probes with available LFP metadata.
3. For each session/probe:
   - skips if already completed;
   - loads the Allen session and LFP handle;
   - extracts natural_scenes stimulus presentations;
   - removes blank presentations where frame == -1;
   - maps image frame IDs to ViT-derived animate/inanimate labels;
   - streams one padded LFP segment at a time;
   - filters / notches / detrends;
   - computes baseline-corrected bandpower;
   - saves only compact final feature files.

This script does NOT:
---------------------
- save raw_padded_lfp_tensor.float32.memmap
- save huge raw LFP chunks
- save stim_power or baseline_power arrays by default
- save X_flat by default

Output structure:
-----------------
OUTPUT_ROOT/
  session_<SESSION_ID>__probe_<PROBE_ID>__<PROBE_NAME>/
    lfp_natural_scenes_bandpower_features.npz
    metadata.json
    presentations_used.csv
    DONE.json

The final .npz contains:
------------------------
X_power:
    shape = (n_presentations, n_channels, n_bands)

y:
    shape = (n_presentations,)
    0 = inanimate
    1 = animate

image_indices:
    shape = (n_presentations,)

presentation_ids:
    shape = (n_presentations,)

channel_ids:
    shape = (n_channels,)

band_names:
    shape = (n_bands,)

Downstream decoding:
--------------------
data = np.load("lfp_natural_scenes_bandpower_features.npz")
X_power = data["X_power"]
X_flat = X_power.reshape(X_power.shape[0], -1)
y = data["y"]
groups = data["image_indices"]
"""

from __future__ import annotations

import json
import pickle
import shutil
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy import signal

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)


# =============================================================================
# Config
# =============================================================================

MANIFEST_PATH = "/media/maria/notsudata/AllenNeuropixels/manifest.json"

VIT_LOGITS_PATH = (
    "/home/maria/ProjectionSort/data/"
    "google_vit-base-patch16-224_embeddings_logits.pkl"
)

OUTPUT_ROOT = Path(
    "/media/maria/notsudata/NeuropixelDataProc/"
    "lfp_natural_scenes_all_probes_streaming"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Set to None to run all sessions with available LFP probes.
# For testing, use:
# SESSION_IDS = [739448407]
SESSION_IDS: Optional[list[int]] = None

# Set to None to run all available probes.
# For testing, use:
# PROBE_DESCRIPTIONS = ["probeA"]
PROBE_DESCRIPTIONS: Optional[list[str]] = None

# Skip folders that already contain final .npz or DONE.json.
SKIP_ALREADY_DONE = True

# If True, incomplete job folders are cleaned before retry.
# Completed jobs are never cleaned.
OVERWRITE_INCOMPLETE = True

# If True, the script also saves X_flat into the .npz.
# This duplicates information and uses more space.
SAVE_X_FLAT = False

# Small metadata files are useful and tiny.
SAVE_SMALL_METADATA = True

# Baseline window relative to stimulus onset.
BASELINE_START = -0.25
BASELINE_END = 0.0

# Padding around baseline/stimulus before filtering.
FILTER_PAD_SEC = 1.0

# Allen ecephys data are US-collected, usually 60 Hz line noise.
LINE_FREQ_HZ: Optional[float] = 60.0
MAX_NOTCH_HZ = 500.0

# Optional filters. Starting conservative.
HIGHPASS_HZ: Optional[float] = None
LOWPASS_HZ: Optional[float] = None

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 80.0),
    "mid_gamma": (80.0, 150.0),
    "high_gamma": (150.0, 250.0),
}

EPS = 1e-12

PRINT_EVERY_PRESENTATIONS = 100


# =============================================================================
# General utilities
# =============================================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_name(x: Any) -> str:
    s = str(x)
    out = []

    for ch in s:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")

    return "".join(out)


def job_output_dir(session_id: int, probe_id: int, probe_name: str) -> Path:
    return OUTPUT_ROOT / f"session_{session_id}__probe_{probe_id}__{safe_name(probe_name)}"


def final_npz_path(out_dir: Path) -> Path:
    return out_dir / "lfp_natural_scenes_bandpower_features.npz"


def done_json_path(out_dir: Path) -> Path:
    return out_dir / "DONE.json"


def error_json_path(out_dir: Path) -> Path:
    return out_dir / "ERROR.json"


def is_done(out_dir: Path) -> bool:
    return final_npz_path(out_dir).exists() or done_json_path(out_dir).exists()


def clean_incomplete_output_dir(out_dir: Path) -> None:
    """
    Clean an incomplete output folder before retrying.

    Safety:
    - Only touches the job-specific folder.
    - Never cleans folders that already look completed.
    """
    if not out_dir.exists():
        return

    if is_done(out_dir):
        return

    for path in out_dir.iterdir():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def json_safe(obj: Any) -> Any:
    """
    Convert NumPy / pandas-ish objects into JSON-safe values.
    """
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [json_safe(v) for v in obj]

    if isinstance(obj, tuple):
        return [json_safe(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        value = float(obj)
        if np.isnan(value) or np.isinf(value):
            return None
        return value

    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    if pd.isna(obj):
        return None

    return obj


# =============================================================================
# ViT label loading
# =============================================================================

def load_vit_array(vit_logits_path: str) -> np.ndarray:
    """
    Load ViT logits from .pkl, .pickle, .npz, or .npy.

    Expected:
        either a dict-like object with key 'natural_scenes',
        or a direct array of shape (n_images, 1000).
    """
    path = Path(vit_logits_path)

    if not path.exists():
        raise FileNotFoundError(f"ViT logits file not found: {path}")

    if path.suffix == ".npz":
        obj = np.load(path, allow_pickle=True)

        if "natural_scenes" not in obj:
            raise KeyError(
                f"Expected key 'natural_scenes' in {path}. "
                f"Found keys: {list(obj.keys())}"
            )

        vit = obj["natural_scenes"]

    elif path.suffix == ".npy":
        vit = np.load(path, allow_pickle=True)

    elif path.suffix in [".pkl", ".pickle"]:
        with open(path, "rb") as f:
            obj = pickle.load(f)

        if isinstance(obj, dict):
            if "natural_scenes" not in obj:
                raise KeyError(
                    f"Expected key 'natural_scenes' in pickle. "
                    f"Found keys: {list(obj.keys())}"
                )
            vit = obj["natural_scenes"]
        else:
            vit = obj

    else:
        raise ValueError(
            f"Unsupported ViT file extension: {path.suffix}. "
            "Use .pkl, .pickle, .npz, or .npy."
        )

    vit = np.asarray(vit)

    if vit.ndim != 2 or vit.shape[1] != 1000:
        raise ValueError(f"Expected ViT logits shape (n_images, 1000), got {vit.shape}")

    return vit


def load_vit_animate_labels(vit_logits_path: str) -> np.ndarray:
    """
    Derive image-level animate/inanimate labels from ImageNet top-1.

    Rule:
        top1 <= 397 -> animate
        top1 > 397  -> inanimate

    Returns:
        image_labels:
            shape (n_images,)
            0 = inanimate
            1 = animate
    """
    vit = load_vit_array(vit_logits_path)

    top1 = np.argmax(vit, axis=1)
    image_labels = (top1 <= 397).astype(np.int64)

    print(f"Loaded ViT logits: {vit.shape}")
    print(f"Image-level label counts [inanimate, animate]: {np.bincount(image_labels)}")
    print("Convention: 0 = inanimate, 1 = animate")

    return image_labels


# =============================================================================
# Allen job discovery
# =============================================================================

def load_probe_jobs(cache: EcephysProjectCache) -> pd.DataFrame:
    """
    Load candidate session/probe jobs from Allen metadata.

    Uses cache.get_probes() and filters to has_lfp_data=True if available.
    """
    print("\n" + "=" * 80)
    print("Loading Allen probe metadata")
    print("=" * 80)

    probes = cache.get_probes().copy()

    probes = probes.reset_index()

    # AllenSDK versions differ slightly in index naming.
    if "id" in probes.columns and "probe_id" not in probes.columns:
        probes = probes.rename(columns={"id": "probe_id"})

    if "probe_id" not in probes.columns:
        probes = probes.rename(columns={probes.columns[0]: "probe_id"})

    if "ecephys_session_id" not in probes.columns:
        raise ValueError(
            "Expected 'ecephys_session_id' in probe table. "
            f"Columns: {list(probes.columns)}"
        )

    if "description" not in probes.columns:
        probes["description"] = probes["probe_id"].map(lambda x: f"probe_{x}")

    if "has_lfp_data" in probes.columns:
        before = len(probes)
        probes = probes[probes["has_lfp_data"] == True].copy()
        print(f"Filtered probes with has_lfp_data=True: {len(probes)} / {before}")
    else:
        print("No 'has_lfp_data' column found; will try all probes and skip failures.")

    probes["ecephys_session_id"] = probes["ecephys_session_id"].astype(int)
    probes["probe_id"] = probes["probe_id"].astype(int)

    if SESSION_IDS is not None:
        session_set = set(map(int, SESSION_IDS))
        probes = probes[probes["ecephys_session_id"].isin(session_set)].copy()

    if PROBE_DESCRIPTIONS is not None:
        desc_set = set(PROBE_DESCRIPTIONS)
        probes = probes[probes["description"].astype(str).isin(desc_set)].copy()

    probes = probes.sort_values(
        ["ecephys_session_id", "description", "probe_id"]
    ).reset_index(drop=True)

    print(f"Candidate session/probe jobs: {len(probes)}")

    if len(probes) == 0:
        raise ValueError("No candidate jobs found after filtering.")

    return probes


def summarize_jobs_with_done_status(jobs: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in jobs.iterrows():
        session_id = int(row["ecephys_session_id"])
        probe_id = int(row["probe_id"])
        probe_name = str(row["description"])
        out_dir = job_output_dir(session_id, probe_id, probe_name)

        rows.append(
            {
                "session_id": session_id,
                "probe_id": probe_id,
                "probe_name": probe_name,
                "out_dir": str(out_dir),
                "done": is_done(out_dir),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# LFP utilities
# =============================================================================

def infer_lfp_sampling_rate(session, probe_id: int, lfp: xr.DataArray) -> float:
    """
    Prefer session.probes['lfp_sampling_rate']; fall back to median LFP time step.
    """
    if "lfp_sampling_rate" in session.probes.columns:
        fs = float(session.probes.loc[probe_id, "lfp_sampling_rate"])
        if np.isfinite(fs) and fs > 0:
            return fs

    times = np.asarray(lfp["time"].values, dtype=np.float64)
    dt = np.median(np.diff(times))
    fs = 1.0 / dt

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Could not infer LFP sampling rate")

    return float(fs)


def get_lfp_time_and_channel_info(
    lfp: xr.DataArray,
) -> tuple[str, str, np.ndarray, np.ndarray]:
    """
    Get dimension names and coordinates without loading the full LFP values.
    """
    if "time" not in lfp.dims:
        raise ValueError(f"Expected LFP to have 'time' dimension. Got dims={lfp.dims}")

    non_time_dims = [d for d in lfp.dims if d != "time"]

    if len(non_time_dims) != 1:
        raise ValueError(f"Expected exactly one non-time dimension. Got dims={lfp.dims}")

    time_dim = "time"
    channel_dim = non_time_dims[0]

    times = np.asarray(lfp[time_dim].values, dtype=np.float64)
    channel_ids = np.asarray(lfp[channel_dim].values)

    return time_dim, channel_dim, times, channel_ids


def load_lfp_segment(
    lfp: xr.DataArray,
    time_dim: str,
    channel_dim: str,
    i0: int,
    i1: int,
) -> np.ndarray:
    """
    Load one small LFP segment from xarray.

    Returns:
        segment:
            shape (n_time, n_channels)
    """
    segment_da = lfp.isel({time_dim: slice(i0, i1)})
    segment_da = segment_da.transpose(time_dim, channel_dim)

    segment = np.asarray(segment_da.values, dtype=np.float32)

    if segment.ndim != 2:
        raise ValueError(f"Expected 2D LFP segment, got shape {segment.shape}")

    return segment


# =============================================================================
# Stimulus table
# =============================================================================

def get_natural_scenes_presentations(session) -> pd.DataFrame:
    """
    Get natural-scenes presentations and explicitly remove frame == -1 blanks.
    """
    presentations = session.stimulus_presentations[
        session.stimulus_presentations.stimulus_name == "natural_scenes"
    ].copy()

    if len(presentations) == 0:
        raise ValueError("No natural_scenes presentations found")

    for col in ["start_time", "frame"]:
        if col not in presentations.columns:
            raise ValueError(
                f"Expected column '{col}'. Available columns: "
                f"{list(presentations.columns)}"
            )

    before = len(presentations)

    presentations["start_time"] = pd.to_numeric(
        presentations["start_time"],
        errors="coerce",
    )

    presentations["frame"] = pd.to_numeric(
        presentations["frame"],
        errors="coerce",
    )

    presentations = presentations.dropna(subset=["start_time", "frame"]).copy()
    presentations["frame"] = presentations["frame"].astype(int)

    n_blank = int((presentations["frame"] == -1).sum())
    if n_blank:
        print(f"Filtering out {n_blank} blank presentations with frame == -1")

    n_other_negative = int((presentations["frame"] < -1).sum())
    if n_other_negative:
        print(f"Filtering out {n_other_negative} presentations with frame < -1")

    presentations = presentations[presentations["frame"] >= 0].copy()

    after = len(presentations)

    if after == 0:
        raise ValueError("No valid natural-scenes image presentations left")

    print(f"Natural-scenes presentations before filtering: {before}")
    print(f"Natural-scenes presentations after filtering:  {after}")
    print(
        f"Frame range after filtering: "
        f"{presentations['frame'].min()} to {presentations['frame'].max()}"
    )

    return presentations


def add_stimulus_end_times(presentations: pd.DataFrame) -> pd.DataFrame:
    """
    Add clean stimulus start/end/duration columns from the Allen table.

    Uses:
        stop_time if present
    otherwise:
        start_time + duration
    """
    presentations = presentations.copy()

    presentations["start_time"] = pd.to_numeric(
        presentations["start_time"],
        errors="coerce",
    )

    starts = presentations["start_time"].to_numpy(dtype=float)

    if "stop_time" in presentations.columns:
        presentations["stop_time"] = pd.to_numeric(
            presentations["stop_time"],
            errors="coerce",
        )
        ends = presentations["stop_time"].to_numpy(dtype=float)

    elif "duration" in presentations.columns:
        presentations["duration"] = pd.to_numeric(
            presentations["duration"],
            errors="coerce",
        )
        ends = starts + presentations["duration"].to_numpy(dtype=float)

    else:
        raise ValueError(
            "Presentation table must contain either 'stop_time' or 'duration'. "
            f"Available columns: {list(presentations.columns)}"
        )

    valid = np.isfinite(starts) & np.isfinite(ends) & (ends > starts)

    if (~valid).sum() > 0:
        print(f"Dropping {(~valid).sum()} presentations with invalid timing")

    presentations = presentations.iloc[np.where(valid)[0]].copy()

    presentations["_stim_start_time"] = starts[valid]
    presentations["_stim_end_time"] = ends[valid]
    presentations["_stim_duration"] = (
        presentations["_stim_end_time"] - presentations["_stim_start_time"]
    )

    print(
        "Stimulus durations from table: "
        f"min={presentations['_stim_duration'].min():.6f}s, "
        f"median={presentations['_stim_duration'].median():.6f}s, "
        f"max={presentations['_stim_duration'].max():.6f}s"
    )

    return presentations


def choose_common_stimulus_duration(
    presentations: pd.DataFrame,
    fs: float,
) -> tuple[float, int]:
    """
    Use the shortest actual natural-scenes duration so every stimulus window
    has equal length and fits inside the true stimulus interval.
    """
    durations = presentations["_stim_duration"].to_numpy(dtype=float)

    common_duration = float(np.min(durations))
    n_samples = int(np.floor(common_duration * fs))

    if n_samples <= 1:
        raise ValueError(
            f"Common stimulus duration too short: "
            f"{common_duration}s -> {n_samples} samples"
        )

    common_duration = n_samples / fs

    print(f"Using common stimulus duration: {common_duration:.6f}s")
    print(f"Stimulus samples per presentation: {n_samples}")

    return common_duration, n_samples


def compute_padded_window_geometry(
    fs: float,
    common_stim_duration: float,
) -> dict[str, Any]:
    """
    Define one common padded window relative to stimulus onset.
    """
    baseline_duration = BASELINE_END - BASELINE_START

    if baseline_duration <= 0:
        raise ValueError("Invalid baseline window")

    padded_start_rel = min(BASELINE_START, 0.0) - FILTER_PAD_SEC
    padded_end_rel = max(BASELINE_END, common_stim_duration) + FILTER_PAD_SEC

    padded_duration = padded_end_rel - padded_start_rel
    padded_n_samples = int(np.ceil(padded_duration * fs))

    if padded_n_samples <= 1:
        raise ValueError("Padded segment too short")

    padded_duration = padded_n_samples / fs
    padded_end_rel = padded_start_rel + padded_duration

    baseline_start_idx = int(round((BASELINE_START - padded_start_rel) * fs))
    baseline_n_samples = int(np.floor(baseline_duration * fs))

    stim_start_idx = int(round((0.0 - padded_start_rel) * fs))
    stim_n_samples = int(np.floor(common_stim_duration * fs))

    if baseline_start_idx < 0:
        raise ValueError("Computed negative baseline_start_idx")

    if stim_start_idx < 0:
        raise ValueError("Computed negative stim_start_idx")

    if baseline_start_idx + baseline_n_samples > padded_n_samples:
        raise ValueError("Baseline window exceeds padded segment")

    if stim_start_idx + stim_n_samples > padded_n_samples:
        raise ValueError("Stimulus window exceeds padded segment")

    geom = {
        "_fs": float(fs),
        "padded_start_rel": float(padded_start_rel),
        "padded_end_rel": float(padded_end_rel),
        "padded_duration": float(padded_duration),
        "padded_n_samples": int(padded_n_samples),
        "baseline_start_idx": int(baseline_start_idx),
        "baseline_n_samples": int(baseline_n_samples),
        "stim_start_idx": int(stim_start_idx),
        "stim_n_samples": int(stim_n_samples),
    }

    print("Window geometry:")
    for k, v in geom.items():
        print(f"  {k}: {v}")

    return geom


def filter_valid_presentations_for_streaming(
    presentations: pd.DataFrame,
    times: np.ndarray,
    geom: dict[str, Any],
) -> pd.DataFrame:
    """
    Keep presentations whose padded window fits inside the LFP recording and
    whose chosen stimulus window fits inside the true stimulus interval.
    """
    t_min = float(times[0])
    t_max = float(times[-1])

    fs = float(geom["_fs"])

    starts = presentations["_stim_start_time"].to_numpy(dtype=float)
    ends = presentations["_stim_end_time"].to_numpy(dtype=float)

    padded_starts = starts + geom["padded_start_rel"]
    padded_ends = starts + geom["padded_end_rel"]

    stim_duration = geom["stim_n_samples"] / fs
    stim_ends = starts + stim_duration

    valid = (
        np.isfinite(padded_starts)
        & np.isfinite(padded_ends)
        & np.isfinite(stim_ends)
        & (padded_starts >= t_min)
        & (padded_ends <= t_max)
        & (stim_ends <= ends)
    )

    print(f"Presentations valid for streaming: {valid.sum()} / {len(valid)}")

    if valid.sum() == 0:
        raise ValueError("No presentations left after padded-window filtering")

    return presentations.iloc[np.where(valid)[0]].copy()


# =============================================================================
# Signal processing helpers
# =============================================================================

def fill_segment_nans(segment: np.ndarray) -> np.ndarray:
    """
    Fill NaNs by interpolation per channel.
    """
    if np.isfinite(segment).all():
        return segment

    out = segment.copy()
    n_time, n_channels = out.shape
    x = np.arange(n_time)

    for ch in range(n_channels):
        y = out[:, ch]
        good = np.isfinite(y)

        if good.all():
            continue

        if good.sum() < 2:
            out[:, ch] = 0.0
        else:
            out[:, ch] = np.interp(x, x[good], y[good])

    return out


def apply_notch_filters_to_segment(
    segment: np.ndarray,
    fs: float,
    line_freq_hz: Optional[float],
    max_notch_hz: float,
    q: float = 30.0,
) -> np.ndarray:
    """
    Apply zero-phase notch filters to one padded presentation segment.
    """
    if line_freq_hz is None:
        return segment

    nyquist = fs / 2.0
    max_freq = min(max_notch_hz, nyquist * 0.95)

    out = segment

    k = 1
    while k * line_freq_hz <= max_freq:
        f0 = k * line_freq_hz
        b, a = signal.iirnotch(w0=f0, Q=q, fs=fs)

        padlen = 3 * max(len(a), len(b))
        if out.shape[0] > padlen:
            out = signal.filtfilt(b, a, out, axis=0)

        k += 1

    return out


def apply_optional_filters_to_segment(
    segment: np.ndarray,
    fs: float,
    highpass_hz: Optional[float],
    lowpass_hz: Optional[float],
) -> np.ndarray:
    """
    Apply optional highpass / lowpass filters to one padded segment.
    """
    out = segment
    nyquist = fs / 2.0

    if highpass_hz is not None:
        if not (0 < highpass_hz < nyquist):
            raise ValueError(f"Invalid highpass_hz={highpass_hz}")

        sos = signal.butter(
            4,
            highpass_hz,
            btype="highpass",
            fs=fs,
            output="sos",
        )

        out = signal.sosfiltfilt(sos, out, axis=0)

    if lowpass_hz is not None:
        if not (0 < lowpass_hz < nyquist):
            raise ValueError(f"Invalid lowpass_hz={lowpass_hz}")

        sos = signal.butter(
            6,
            lowpass_hz,
            btype="lowpass",
            fs=fs,
            output="sos",
        )

        out = signal.sosfiltfilt(sos, out, axis=0)

    return out


def preprocess_segment(segment: np.ndarray, fs: float) -> np.ndarray:
    """
    Fill NaNs and apply filters to one padded segment.
    """
    segment = fill_segment_nans(segment)

    segment = apply_notch_filters_to_segment(
        segment=segment,
        fs=fs,
        line_freq_hz=LINE_FREQ_HZ,
        max_notch_hz=MAX_NOTCH_HZ,
        q=30.0,
    )

    segment = apply_optional_filters_to_segment(
        segment=segment,
        fs=fs,
        highpass_hz=HIGHPASS_HZ,
        lowpass_hz=LOWPASS_HZ,
    )

    return segment


def compute_bandpower_for_window(
    window: np.ndarray,
    fs: float,
    bands: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Welch bandpower for one window.

    Parameters:
        window:
            shape (n_time, n_channels)

    Returns:
        power:
            shape (n_channels, n_bands)

        freqs:
            Welch frequency bins
    """
    if window.ndim != 2:
        raise ValueError(f"Expected 2D window, got shape {window.shape}")

    n_time, _ = window.shape

    window = signal.detrend(window, axis=0, type="constant")

    nperseg = n_time
    noverlap = 0

    freqs, psd = signal.welch(
        window,
        fs=fs,
        axis=0,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        average="mean",
    )

    band_names = list(bands.keys())
    power = np.zeros((window.shape[1], len(band_names)), dtype=np.float32)

    nyquist = fs / 2.0
    df = float(np.median(np.diff(freqs))) if len(freqs) > 1 else fs / n_time

    for b_idx, band_name in enumerate(band_names):
        low, high = bands[band_name]

        if high > nyquist:
            raise ValueError(
                f"Band {band_name} high cutoff {high} exceeds Nyquist {nyquist}"
            )

        mask = (freqs >= low) & (freqs <= high)

        if mask.sum() == 0:
            power[:, b_idx] = np.nan
        elif mask.sum() == 1:
            power[:, b_idx] = psd[mask, :].squeeze(axis=0) * df
        else:
            power[:, b_idx] = np.trapz(psd[mask, :], freqs[mask], axis=0)

    return power, freqs


# =============================================================================
# Core streaming extraction
# =============================================================================

def compute_streaming_lfp_features(
    lfp: xr.DataArray,
    time_dim: str,
    channel_dim: str,
    times: np.ndarray,
    presentations: pd.DataFrame,
    geom: dict[str, Any],
    fs: float,
    n_channels: int,
    global_job_label: str,
) -> np.ndarray:
    """
    Stream LFP segments directly from xarray and compute final features in RAM.

    No raw LFP tensor is saved.
    """
    n_presentations = len(presentations)
    n_bands = len(BANDS)

    X_power = np.zeros((n_presentations, n_channels, n_bands), dtype=np.float32)

    padded_n_samples = int(geom["padded_n_samples"])
    baseline_start_idx = int(geom["baseline_start_idx"])
    baseline_n_samples = int(geom["baseline_n_samples"])
    stim_start_idx = int(geom["stim_start_idx"])
    stim_n_samples = int(geom["stim_n_samples"])

    starts = presentations["_stim_start_time"].to_numpy(dtype=float)

    print("\nStreaming signal processing")
    print("No raw padded LFP tensor will be saved.")
    print(f"X_power shape in RAM: {X_power.shape}")

    for i, stim_start in enumerate(starts):
        padded_start_abs = stim_start + geom["padded_start_rel"]

        i0 = int(np.searchsorted(times, padded_start_abs, side="left"))
        i1 = i0 + padded_n_samples

        segment = load_lfp_segment(
            lfp=lfp,
            time_dim=time_dim,
            channel_dim=channel_dim,
            i0=i0,
            i1=i1,
        )

        if segment.shape != (padded_n_samples, n_channels):
            raise RuntimeError(
                f"Segment shape mismatch at presentation {i}: "
                f"got {segment.shape}, expected {(padded_n_samples, n_channels)}"
            )

        segment = np.asarray(segment, dtype=np.float64)
        segment = preprocess_segment(segment, fs=fs)

        baseline_window = segment[
            baseline_start_idx : baseline_start_idx + baseline_n_samples,
            :,
        ]

        stim_window = segment[
            stim_start_idx : stim_start_idx + stim_n_samples,
            :,
        ]

        stim_power, _ = compute_bandpower_for_window(
            stim_window,
            fs=fs,
            bands=BANDS,
        )

        baseline_power, _ = compute_bandpower_for_window(
            baseline_window,
            fs=fs,
            bands=BANDS,
        )

        corrected = np.log(stim_power + EPS) - np.log(baseline_power + EPS)
        corrected = np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0)

        X_power[i, :, :] = corrected.astype(np.float32)

        if (
            (i + 1) % PRINT_EVERY_PRESENTATIONS == 0
            or (i + 1) == n_presentations
        ):
            left = n_presentations - (i + 1)
            print(
                f"[{global_job_label}] presentations done: "
                f"{i + 1}/{n_presentations}; left: {left}"
            )

    return X_power


# =============================================================================
# Saving
# =============================================================================

def save_job_outputs(
    out_dir: Path,
    session_id: int,
    probe_id: int,
    probe_name: str,
    X_power: np.ndarray,
    y: np.ndarray,
    image_indices: np.ndarray,
    presentation_ids: np.ndarray,
    channel_ids: np.ndarray,
    fs: float,
    common_stim_duration: float,
    geom: dict[str, Any],
    presentations: pd.DataFrame,
    extra_metadata: dict[str, Any],
) -> None:
    """
    Save final compact outputs and small metadata.

    Important:
    np.savez_compressed appends '.npz' if given a filename not ending in .npz.
    Therefore we write to a file handle for the temp file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    final_path = final_npz_path(out_dir)
    tmp_path = out_dir / "lfp_natural_scenes_bandpower_features.tmp"

    band_names = np.asarray(list(BANDS.keys()))

    save_kwargs = dict(
        X_power=X_power,
        y=y,
        image_indices=image_indices,
        presentation_ids=presentation_ids,
        channel_ids=channel_ids,
        band_names=band_names,
        fs_lfp=float(fs),
        baseline_start=float(BASELINE_START),
        baseline_end=float(BASELINE_END),
        common_stim_duration=float(common_stim_duration),
        padded_start_rel=float(geom["padded_start_rel"]),
        padded_end_rel=float(geom["padded_end_rel"]),
        padded_n_samples=int(geom["padded_n_samples"]),
        baseline_start_idx=int(geom["baseline_start_idx"]),
        baseline_n_samples=int(geom["baseline_n_samples"]),
        stim_start_idx=int(geom["stim_start_idx"]),
        stim_n_samples=int(geom["stim_n_samples"]),
        filter_pad_sec=float(FILTER_PAD_SEC),
        line_freq_hz=-1.0 if LINE_FREQ_HZ is None else float(LINE_FREQ_HZ),
        highpass_hz=-1.0 if HIGHPASS_HZ is None else float(HIGHPASS_HZ),
        lowpass_hz=-1.0 if LOWPASS_HZ is None else float(LOWPASS_HZ),
    )

    if SAVE_X_FLAT:
        save_kwargs["X_flat"] = X_power.reshape(X_power.shape[0], -1)

    print(f"Saving compact final NPZ to temp file: {tmp_path}")

    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **save_kwargs)

    tmp_path.replace(final_path)

    if SAVE_SMALL_METADATA:
        presentations.to_csv(out_dir / "presentations_used.csv", index=True)

        metadata = {
            "created_at": now_iso(),
            "session_id": int(session_id),
            "probe_id": int(probe_id),
            "probe_name": str(probe_name),
            "output_npz": str(final_path),
            "X_power_shape": list(map(int, X_power.shape)),
            "label_counts_inanimate_animate": np.bincount(y).astype(int).tolist(),
            "n_unique_images": int(len(np.unique(image_indices))),
            "n_presentations": int(len(presentations)),
            "n_channels": int(len(channel_ids)),
            "n_bands": int(len(BANDS)),
            "band_names": list(BANDS.keys()),
            "fs_lfp": float(fs),
            "baseline_start": float(BASELINE_START),
            "baseline_end": float(BASELINE_END),
            "filter_pad_sec": float(FILTER_PAD_SEC),
            "line_freq_hz": None if LINE_FREQ_HZ is None else float(LINE_FREQ_HZ),
            "highpass_hz": None if HIGHPASS_HZ is None else float(HIGHPASS_HZ),
            "lowpass_hz": None if LOWPASS_HZ is None else float(LOWPASS_HZ),
            "save_x_flat": bool(SAVE_X_FLAT),
            "no_raw_tensor_saved": True,
            "geometry": geom,
            "extra_metadata": extra_metadata,
        }

        with open(out_dir / "metadata.json", "w") as f:
            json.dump(json_safe(metadata), f, indent=2)

        done = {
            "status": "done",
            "created_at": now_iso(),
            "session_id": int(session_id),
            "probe_id": int(probe_id),
            "probe_name": str(probe_name),
            "output_npz": str(final_path),
        }

        with open(done_json_path(out_dir), "w") as f:
            json.dump(json_safe(done), f, indent=2)

    print(f"Saved final features to: {final_path}")


# =============================================================================
# One job
# =============================================================================

def run_one_job(
    cache: EcephysProjectCache,
    image_labels: np.ndarray,
    session_id: int,
    probe_id: int,
    probe_name: str,
    job_index: int,
    total_jobs_to_run: int,
) -> dict[str, Any]:
    """
    Run one session/probe analysis.
    """
    out_dir = job_output_dir(session_id, probe_id, probe_name)

    global_job_label = (
        f"job {job_index}/{total_jobs_to_run} | "
        f"session {session_id} | probe {probe_name}/{probe_id}"
    )

    if SKIP_ALREADY_DONE and is_done(out_dir):
        print(f"\n[{global_job_label}] SKIP: already done at {out_dir}")
        return {
            "session_id": session_id,
            "probe_id": probe_id,
            "probe_name": probe_name,
            "status": "skipped_done",
            "out_dir": str(out_dir),
        }

    out_dir.mkdir(parents=True, exist_ok=True)

    if OVERWRITE_INCOMPLETE:
        clean_incomplete_output_dir(out_dir)

    print("\n" + "=" * 80)
    print(f"START {global_job_label}")
    print("=" * 80)
    print(f"Output folder: {out_dir}")

    try:
        print("Loading Allen session data...")
        session = cache.get_session_data(session_id)

        if probe_id not in session.probes.index:
            raise ValueError(
                f"Probe ID {probe_id} not found in session.probes "
                f"for session {session_id}"
            )

        print("Loading LFP handle...")
        lfp = session.get_lfp(probe_id)

        time_dim, channel_dim, times, channel_ids = get_lfp_time_and_channel_info(lfp)
        fs = infer_lfp_sampling_rate(session, probe_id, lfp)

        print(f"LFP dims: {lfp.dims}")
        print(f"LFP shape: {lfp.shape}")
        print(f"Time range: {times[0]:.3f} to {times[-1]:.3f} s")
        print(f"LFP sampling rate: {fs:.6f} Hz")
        print(f"Nyquist: {fs / 2:.6f} Hz")
        print(f"Channels: {len(channel_ids)}")

        print("\nPreparing natural-scenes table")
        presentations = get_natural_scenes_presentations(session)
        presentations = add_stimulus_end_times(presentations)

        image_indices_all = presentations["frame"].to_numpy(dtype=int)

        if np.any(image_indices_all < 0):
            raise ValueError("Negative image indices survived filtering")

        if image_indices_all.max() >= len(image_labels):
            raise ValueError(
                f"Max frame={image_indices_all.max()} but image_labels "
                f"length={len(image_labels)}"
            )

        common_stim_duration, _ = choose_common_stimulus_duration(
            presentations=presentations,
            fs=fs,
        )

        geom = compute_padded_window_geometry(
            fs=fs,
            common_stim_duration=common_stim_duration,
        )

        presentations = filter_valid_presentations_for_streaming(
            presentations=presentations,
            times=times,
            geom=geom,
        )

        image_indices = presentations["frame"].to_numpy(dtype=int)
        presentation_ids = presentations.index.values
        y = image_labels[image_indices]

        print(f"Final presentations: {len(presentations)}")
        print(f"Unique images: {len(np.unique(image_indices))}")
        print(f"Label counts [inanimate, animate]: {np.bincount(y)}")

        X_power = compute_streaming_lfp_features(
            lfp=lfp,
            time_dim=time_dim,
            channel_dim=channel_dim,
            times=times,
            presentations=presentations,
            geom=geom,
            fs=fs,
            n_channels=len(channel_ids),
            global_job_label=global_job_label,
        )

        print("\nFinal shapes")
        print(f"X_power:          {X_power.shape}")
        print(f"y:                {y.shape}")
        print(f"image_indices:    {image_indices.shape}")
        print(f"presentation_ids: {presentation_ids.shape}")
        print(f"channel_ids:      {channel_ids.shape}")
        print(f"bands:            {list(BANDS.keys())}")

        probe_row = {}
        if probe_id in session.probes.index:
            probe_row = session.probes.loc[probe_id].to_dict()

        extra_metadata = {
            "session_table_probe_row": probe_row,
            "stimulus_name": "natural_scenes",
        }

        save_job_outputs(
            out_dir=out_dir,
            session_id=session_id,
            probe_id=probe_id,
            probe_name=probe_name,
            X_power=X_power,
            y=y,
            image_indices=image_indices,
            presentation_ids=presentation_ids,
            channel_ids=channel_ids,
            fs=fs,
            common_stim_duration=common_stim_duration,
            geom=geom,
            presentations=presentations,
            extra_metadata=extra_metadata,
        )

        print(f"[{global_job_label}] DONE")

        return {
            "session_id": session_id,
            "probe_id": probe_id,
            "probe_name": probe_name,
            "status": "done",
            "out_dir": str(out_dir),
            "n_presentations": int(X_power.shape[0]),
            "n_channels": int(X_power.shape[1]),
            "n_bands": int(X_power.shape[2]),
        }

    except Exception as e:
        err = {
            "status": "error",
            "created_at": now_iso(),
            "session_id": int(session_id),
            "probe_id": int(probe_id),
            "probe_name": str(probe_name),
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        }

        with open(error_json_path(out_dir), "w") as f:
            json.dump(json_safe(err), f, indent=2)

        print(f"[{global_job_label}] ERROR: {type(e).__name__}: {e}")
        print(f"Error details saved to: {error_json_path(out_dir)}")

        return {
            "session_id": session_id,
            "probe_id": probe_id,
            "probe_name": probe_name,
            "status": "error",
            "out_dir": str(out_dir),
            "error": str(e),
        }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print("=" * 80)
    print("Allen Neuropixels LFP natural-scenes master pipeline")
    print("=" * 80)
    print(f"Started at: {now_iso()}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"ViT logits: {VIT_LOGITS_PATH}")
    print(f"Output root: {OUTPUT_ROOT}")
    print("Huge raw tensor saving: DISABLED")

    print("\n" + "=" * 80)
    print("Loading ViT labels")
    print("=" * 80)

    image_labels = load_vit_animate_labels(VIT_LOGITS_PATH)

    print("\n" + "=" * 80)
    print("Creating Allen cache")
    print("=" * 80)

    cache = EcephysProjectCache.from_warehouse(manifest=MANIFEST_PATH)

    jobs = load_probe_jobs(cache)

    job_status = summarize_jobs_with_done_status(jobs)

    job_status_path = OUTPUT_ROOT / "job_status_initial.csv"
    job_status.to_csv(job_status_path, index=False)

    n_total = len(job_status)
    n_done_existing = int(job_status["done"].sum())
    n_to_run = int((~job_status["done"]).sum())

    print("\n" + "=" * 80)
    print("Job summary")
    print("=" * 80)
    print(f"Total candidate jobs: {n_total}")
    print(f"Already done:         {n_done_existing}")
    print(f"Left to run:          {n_to_run}")
    print(f"Initial job table:    {job_status_path}")

    if n_to_run == 0:
        print("Nothing left to run. Goblin may rest.")
        return

    jobs_to_run = job_status[~job_status["done"]].copy().reset_index(drop=True)

    results = []

    for idx, row in jobs_to_run.iterrows():
        job_index = idx + 1
        left_after_this = n_to_run - job_index

        print("\n" + "#" * 80)
        print(
            f"MASTER PROGRESS: starting job {job_index}/{n_to_run}; "
            f"left after this: {left_after_this}"
        )
        print("#" * 80)

        result = run_one_job(
            cache=cache,
            image_labels=image_labels,
            session_id=int(row["session_id"]),
            probe_id=int(row["probe_id"]),
            probe_name=str(row["probe_name"]),
            job_index=job_index,
            total_jobs_to_run=n_to_run,
        )

        results.append(result)

        results_df = pd.DataFrame(results)
        results_path = OUTPUT_ROOT / "run_results_so_far.csv"
        results_df.to_csv(results_path, index=False)

        n_done_now = int((results_df["status"] == "done").sum())
        n_skipped_now = int((results_df["status"] == "skipped_done").sum())
        n_error_now = int((results_df["status"] == "error").sum())
        n_finished_now = len(results_df)
        n_left_now = n_to_run - n_finished_now

        print("\n" + "-" * 80)
        print("MASTER PROGRESS UPDATE")
        print("-" * 80)
        print(f"Finished this run: {n_finished_now}/{n_to_run}")
        print(f"Successful:         {n_done_now}")
        print(f"Skipped:            {n_skipped_now}")
        print(f"Errors:             {n_error_now}")
        print(f"Left to run:        {n_left_now}")
        print(f"Results table:      {results_path}")

    final_results = pd.DataFrame(results)
    final_results_path = OUTPUT_ROOT / "run_results_final.csv"
    final_results.to_csv(final_results_path, index=False)

    final_job_status = summarize_jobs_with_done_status(jobs)
    final_job_status_path = OUTPUT_ROOT / "job_status_final.csv"
    final_job_status.to_csv(final_job_status_path, index=False)

    print("\n" + "=" * 80)
    print("MASTER PIPELINE COMPLETE")
    print("=" * 80)
    print(f"Finished at:          {now_iso()}")
    print(f"Final results table:  {final_results_path}")
    print(f"Final job status:     {final_job_status_path}")
    print(f"Total candidate jobs: {n_total}")
    print(f"Already done before:  {n_done_existing}")
    print(f"Attempted this run:   {len(final_results)}")
    print(f"Done after run:       {int(final_job_status['done'].sum())}")


if __name__ == "__main__":
    main()