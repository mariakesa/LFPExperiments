"""
Allen Neuropixels LFP natural-scenes animate/inanimate ERP map extractor.

What this script does
---------------------
For every Allen ecephys session/probe with available LFP data:

1. Loads natural_scenes stimulus presentations.
2. Removes blank frames where frame == -1.
3. Maps each image frame to animate/inanimate using ViT ImageNet top-1 labels:
      top1 <= 397 -> animate
      top1 > 397  -> inanimate
4. Streams one LFP segment at a time around stimulus onset.
5. Optionally notch/high-pass/low-pass filters each segment.
6. Baseline-corrects each channel using a pre-stimulus baseline window.
7. Averages LFP waveforms separately over:
      - animate presentations
      - inanimate presentations
8. Saves channel x time ERP maps and summary scores.
9. Writes quicklook heatmaps and average-waveform plots.
10. Writes a global ranking CSV so you can inspect probes/channels with strong
    animate ERPs first.

Output structure
----------------
OUTPUT_ROOT/
  session_<SESSION_ID>__probe_<PROBE_ID>__<PROBE_NAME>/
    lfp_natural_scenes_animate_inanimate_erp_maps.npz
    erp_channel_scores.csv
    metadata.json
    presentations_used.csv
    quicklook_animate_map.png
    quicklook_inanimate_map.png
    quicklook_difference_map.png
    quicklook_mean_waveforms.png
    DONE.json

Main NPZ contents
-----------------
erp_animate:
    shape = (n_channels, n_times)

erp_inanimate:
    shape = (n_channels, n_times)

erp_difference:
    animate - inanimate, shape = (n_channels, n_times)

time_rel:
    time in seconds relative to stimulus onset, shape = (n_times,)

channel_ids:
    Allen LFP channel ids, shape = (n_channels,)

n_animate, n_inanimate:
    number of presentations averaged in each class

Notes
-----
This is intentionally an ERP/discovery script, not a hypothesis-test script.
It is designed to find probes/channels/windows where animate images evoke a
consistent phase-locked LFP response.
"""

from __future__ import annotations

import json
import os
import pickle
import multiprocessing as mp
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import xarray as xr
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)
import time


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
    "lfp_natural_scenes_animate_inanimate_erp_maps"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Set to None to run all sessions/probes with LFP.
# For testing:
# SESSION_IDS = [831882777]
SESSION_IDS: Optional[list[int]] = None

# Set to None to run all probes.
# For testing:
# PROBE_DESCRIPTIONS = ["probeA"]
PROBE_DESCRIPTIONS: Optional[list[str]] = None

SKIP_ALREADY_DONE = True
OVERWRITE_INCOMPLETE = True
SAVE_QUICKLOOK_PLOTS = True

# Parallelization.
# Parallelize across independent session/probe jobs. Each worker creates its own
# Allen cache/session handle; one probe is still streamed sequentially inside
# that worker to avoid saving huge raw trial tensors.
# Start with 2. Increase only if disk I/O and RAM are comfortable.
MAX_WORKERS = int(os.environ.get("ERP_MAX_WORKERS", "2"))

# Safety/debug controls.
# 1 = run one pending job serially before launching the process pool. This catches
# systematic bugs immediately instead of producing hundreds of identical errors.
SMOKE_TEST_FIRST = int(os.environ.get("ERP_SMOKE_TEST_FIRST", "1"))

# 1 = if the smoke-test job errors, stop immediately and print the error.
ABORT_IF_SMOKE_TEST_FAILS = int(os.environ.get("ERP_ABORT_IF_SMOKE_TEST_FAILS", "1"))

# Multiprocessing start method. On Linux the default is fork, but AllenSDK/xarray/
# HDF5-backed file handles can behave badly after fork. spawn is slower but safer.
MP_START_METHOD = os.environ.get("ERP_MP_START_METHOD", "spawn")

# Avoid each worker spawning lots of BLAS/OpenMP threads and turning the machine
# into a tiny space heater. These must be set before heavy numeric libraries
# initialize in a fresh spawned worker.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# ERP window relative to stimulus onset.
# Natural-scenes presentations are short, so keep a compact post-stimulus window.
PRE_TIME = 0.25
POST_TIME = 0.35

# Baseline window relative to stimulus onset.
BASELINE_START = -0.25
BASELINE_END = 0.0

# Padding used before filtering to avoid edge artifacts.
FILTER_PAD_SEC = 1.0

# Allen ecephys data are US-collected, usually 60 Hz line noise.
LINE_FREQ_HZ: Optional[float] = 60.0
MAX_NOTCH_HZ = 500.0
NOTCH_Q = 30.0

# For classical ERP maps, a low-pass often helps reveal phase-locked deflections.
# Set LOWPASS_HZ = None if you want raw-ish broadband LFP after notch only.
HIGHPASS_HZ: Optional[float] = None
LOWPASS_HZ: Optional[float] = 40.0

# Score windows for ERP detection, relative to stimulus onset.
# These are deliberately simple discovery statistics.
ERP_SCORE_START = 0.03
ERP_SCORE_END = 0.25

PRINT_EVERY_PRESENTATIONS = 250
EPS = 1e-12

# -----------------------------------------------------------------------------
# Interference metrics
# -----------------------------------------------------------------------------
# These metrics ask whether single-trial LFP waveforms add coherently
# across presentations or cancel when averaged. They are computed online
# from sufficient statistics, so the script still does NOT save the raw
# trial tensor.
COMPUTE_INTERFERENCE_METRICS = True

# Pairwise waveform alignment is computed in the ERP score window only.
COMPUTE_PAIRWISE_ALIGNMENT = True

# Frequency-domain constructive interference. Uses FFTs of the score-window
# waveform and compares |mean FFT|^2 to mean |FFT|^2.
COMPUTE_SPECTRAL_INTERFERENCE = True

# Phase-locking value in classical LFP bands. This is more expensive because
# it runs bandpass + Hilbert per trial. Turn off if the run is too slow.
COMPUTE_PHASE_LOCKING = True
PHASE_LOCKING_BANDS = (
    (1.0, 4.0, "delta_1_4"),
    (4.0, 8.0, "theta_4_8"),
    (8.0, 12.0, "alpha_8_12"),
    (13.0, 30.0, "beta_13_30"),
    (30.0, 40.0, "low_gamma_30_40"),
)


# =============================================================================
# General utilities
# =============================================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_name(x: Any) -> str:
    s = str(x)
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s)


def job_output_dir(session_id: int, probe_id: int, probe_name: str) -> Path:
    return OUTPUT_ROOT / f"session_{session_id}__probe_{probe_id}__{safe_name(probe_name)}"


def final_npz_path(out_dir: Path) -> Path:
    return out_dir / "lfp_natural_scenes_animate_inanimate_erp_maps.npz"


def done_json_path(out_dir: Path) -> Path:
    return out_dir / "DONE.json"


def error_json_path(out_dir: Path) -> Path:
    return out_dir / "ERROR.json"


def is_done(out_dir: Path) -> bool:
    return final_npz_path(out_dir).exists() or done_json_path(out_dir).exists()


def clean_incomplete_output_dir(out_dir: Path) -> None:
    if not out_dir.exists() or is_done(out_dir):
        return

    for path in out_dir.iterdir():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def json_safe(obj: Any) -> Any:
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
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


# =============================================================================
# ViT label loading
# =============================================================================

def load_vit_array(vit_logits_path: str) -> np.ndarray:
    path = Path(vit_logits_path)
    if not path.exists():
        raise FileNotFoundError(f"ViT logits file not found: {path}")

    if path.suffix == ".npz":
        obj = np.load(path, allow_pickle=True)
        if "natural_scenes" not in obj:
            raise KeyError(f"Expected key 'natural_scenes'. Found keys: {list(obj.keys())}")
        vit = obj["natural_scenes"]
    elif path.suffix == ".npy":
        vit = np.load(path, allow_pickle=True)
    elif path.suffix in [".pkl", ".pickle"]:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            if "natural_scenes" not in obj:
                raise KeyError(f"Expected key 'natural_scenes'. Found keys: {list(obj.keys())}")
            vit = obj["natural_scenes"]
        else:
            vit = obj
    else:
        raise ValueError(f"Unsupported ViT file extension: {path.suffix}")

    vit = np.asarray(vit)
    if vit.ndim != 2 or vit.shape[1] != 1000:
        raise ValueError(f"Expected ViT logits shape (n_images, 1000), got {vit.shape}")
    return vit


def load_vit_animate_labels(vit_logits_path: str) -> np.ndarray:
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
    print("\n" + "=" * 80)
    print("Loading Allen probe metadata")
    print("=" * 80)

    probes = cache.get_probes().copy().reset_index()

    if "id" in probes.columns and "probe_id" not in probes.columns:
        probes = probes.rename(columns={"id": "probe_id"})
    if "probe_id" not in probes.columns:
        probes = probes.rename(columns={probes.columns[0]: "probe_id"})
    if "ecephys_session_id" not in probes.columns:
        raise ValueError(f"Expected ecephys_session_id in probe table. Columns: {list(probes.columns)}")
    if "description" not in probes.columns:
        probes["description"] = probes["probe_id"].map(lambda x: f"probe_{x}")

    if "has_lfp_data" in probes.columns:
        before = len(probes)
        probes = probes[probes["has_lfp_data"] == True].copy()
        print(f"Filtered probes with has_lfp_data=True: {len(probes)} / {before}")
    else:
        print("No has_lfp_data column found; will try all probes and skip failures.")

    probes["ecephys_session_id"] = probes["ecephys_session_id"].astype(int)
    probes["probe_id"] = probes["probe_id"].astype(int)

    if SESSION_IDS is not None:
        probes = probes[probes["ecephys_session_id"].isin(set(map(int, SESSION_IDS)))].copy()
    if PROBE_DESCRIPTIONS is not None:
        probes = probes[probes["description"].astype(str).isin(set(PROBE_DESCRIPTIONS))].copy()

    probes = probes.sort_values(["ecephys_session_id", "description", "probe_id"]).reset_index(drop=True)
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


def get_lfp_time_and_channel_info(lfp: xr.DataArray) -> tuple[str, str, np.ndarray, np.ndarray]:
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


def load_lfp_segment(lfp: xr.DataArray, time_dim: str, channel_dim: str, i0: int, i1: int) -> np.ndarray:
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
    presentations = session.stimulus_presentations[
        session.stimulus_presentations.stimulus_name == "natural_scenes"
    ].copy()

    if len(presentations) == 0:
        raise ValueError("No natural_scenes presentations found")

    for col in ["start_time", "frame"]:
        if col not in presentations.columns:
            raise ValueError(f"Expected column {col}. Columns: {list(presentations.columns)}")

    before = len(presentations)
    presentations["start_time"] = pd.to_numeric(presentations["start_time"], errors="coerce")
    presentations["frame"] = pd.to_numeric(presentations["frame"], errors="coerce")
    presentations = presentations.dropna(subset=["start_time", "frame"]).copy()
    presentations["frame"] = presentations["frame"].astype(int)

    n_blank = int((presentations["frame"] == -1).sum())
    if n_blank:
        print(f"Filtering out {n_blank} blank presentations with frame == -1")

    presentations = presentations[presentations["frame"] >= 0].copy()
    after = len(presentations)

    if after == 0:
        raise ValueError("No valid natural-scenes image presentations left")

    print(f"Natural-scenes presentations before filtering: {before}")
    print(f"Natural-scenes presentations after filtering:  {after}")
    print(f"Frame range: {presentations['frame'].min()} to {presentations['frame'].max()}")
    return presentations


def add_stimulus_end_times(presentations: pd.DataFrame) -> pd.DataFrame:
    presentations = presentations.copy()
    presentations["start_time"] = pd.to_numeric(presentations["start_time"], errors="coerce")
    starts = presentations["start_time"].to_numpy(dtype=float)

    if "stop_time" in presentations.columns:
        presentations["stop_time"] = pd.to_numeric(presentations["stop_time"], errors="coerce")
        ends = presentations["stop_time"].to_numpy(dtype=float)
    elif "duration" in presentations.columns:
        presentations["duration"] = pd.to_numeric(presentations["duration"], errors="coerce")
        ends = starts + presentations["duration"].to_numpy(dtype=float)
    else:
        raise ValueError("Presentation table must contain either stop_time or duration")

    valid = np.isfinite(starts) & np.isfinite(ends) & (ends > starts)
    if (~valid).sum() > 0:
        print(f"Dropping {(~valid).sum()} presentations with invalid timing")

    presentations = presentations.iloc[np.where(valid)[0]].copy()
    presentations["_stim_start_time"] = starts[valid]
    presentations["_stim_end_time"] = ends[valid]
    presentations["_stim_duration"] = presentations["_stim_end_time"] - presentations["_stim_start_time"]

    print(
        "Stimulus durations: "
        f"min={presentations['_stim_duration'].min():.6f}s, "
        f"median={presentations['_stim_duration'].median():.6f}s, "
        f"max={presentations['_stim_duration'].max():.6f}s"
    )
    return presentations


def compute_window_geometry(fs: float) -> dict[str, Any]:
    if PRE_TIME <= 0 or POST_TIME <= 0:
        raise ValueError("PRE_TIME and POST_TIME must be positive")
    if not (BASELINE_START < BASELINE_END <= 0):
        raise ValueError("Expected baseline window to satisfy BASELINE_START < BASELINE_END <= 0")

    erp_start_rel = -float(PRE_TIME)
    erp_end_rel = float(POST_TIME)
    erp_n_samples = int(np.floor((erp_end_rel - erp_start_rel) * fs))
    if erp_n_samples <= 2:
        raise ValueError("ERP segment too short")

    # Define exact relative time vector from sample geometry.
    time_rel = erp_start_rel + np.arange(erp_n_samples, dtype=np.float64) / fs

    padded_start_rel = erp_start_rel - FILTER_PAD_SEC
    padded_end_rel = erp_end_rel + FILTER_PAD_SEC
    padded_n_samples = int(np.ceil((padded_end_rel - padded_start_rel) * fs))
    padded_end_rel = padded_start_rel + padded_n_samples / fs

    erp_start_idx = int(round((erp_start_rel - padded_start_rel) * fs))
    baseline_mask = (time_rel >= BASELINE_START) & (time_rel < BASELINE_END)
    score_mask = (time_rel >= ERP_SCORE_START) & (time_rel <= ERP_SCORE_END)

    if baseline_mask.sum() < 2:
        raise ValueError("Baseline mask has fewer than 2 samples")
    if score_mask.sum() < 2:
        raise ValueError("ERP score mask has fewer than 2 samples")

    geom = {
        "_fs": float(fs),
        "erp_start_rel": float(erp_start_rel),
        "erp_end_rel": float(erp_end_rel),
        "erp_n_samples": int(erp_n_samples),
        "padded_start_rel": float(padded_start_rel),
        "padded_end_rel": float(padded_end_rel),
        "padded_n_samples": int(padded_n_samples),
        "erp_start_idx": int(erp_start_idx),
        "baseline_indices": np.where(baseline_mask)[0].astype(int),
        "score_indices": np.where(score_mask)[0].astype(int),
        "time_rel": time_rel,
    }

    print("Window geometry:")
    for k, v in geom.items():
        if isinstance(v, np.ndarray):
            print(f"  {k}: array shape={v.shape}, first={v[0] if len(v) else None}, last={v[-1] if len(v) else None}")
        else:
            print(f"  {k}: {v}")
    return geom


def filter_valid_presentations_for_streaming(
    presentations: pd.DataFrame,
    times: np.ndarray,
    geom: dict[str, Any],
) -> pd.DataFrame:
    t_min = float(times[0])
    t_max = float(times[-1])

    starts = presentations["_stim_start_time"].to_numpy(dtype=float)
    padded_starts = starts + geom["padded_start_rel"]
    padded_ends = starts + geom["padded_end_rel"]

    valid = (
        np.isfinite(padded_starts)
        & np.isfinite(padded_ends)
        & (padded_starts >= t_min)
        & (padded_ends <= t_max)
    )

    print(f"Presentations valid for streaming: {valid.sum()} / {len(valid)}")
    if valid.sum() == 0:
        raise ValueError("No presentations left after padded-window filtering")

    return presentations.iloc[np.where(valid)[0]].copy()


# =============================================================================
# Signal processing
# =============================================================================

def fill_segment_nans(segment: np.ndarray) -> np.ndarray:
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
    out = segment
    nyquist = fs / 2.0

    if highpass_hz is not None:
        if not (0 < highpass_hz < nyquist):
            raise ValueError(f"Invalid highpass_hz={highpass_hz}")
        sos = signal.butter(4, highpass_hz, btype="highpass", fs=fs, output="sos")
        out = signal.sosfiltfilt(sos, out, axis=0)

    if lowpass_hz is not None:
        if not (0 < lowpass_hz < nyquist):
            raise ValueError(f"Invalid lowpass_hz={lowpass_hz}")
        sos = signal.butter(6, lowpass_hz, btype="lowpass", fs=fs, output="sos")
        out = signal.sosfiltfilt(sos, out, axis=0)

    return out


def preprocess_segment(segment: np.ndarray, fs: float) -> np.ndarray:
    segment = fill_segment_nans(segment)
    segment = apply_notch_filters_to_segment(
        segment=segment,
        fs=fs,
        line_freq_hz=LINE_FREQ_HZ,
        max_notch_hz=MAX_NOTCH_HZ,
        q=NOTCH_Q,
    )
    segment = apply_optional_filters_to_segment(
        segment=segment,
        fs=fs,
        highpass_hz=HIGHPASS_HZ,
        lowpass_hz=LOWPASS_HZ,
    )
    return segment


def baseline_correct_erp_segment(erp_segment: np.ndarray, baseline_indices: np.ndarray) -> np.ndarray:
    """
    erp_segment shape: (n_time, n_channels)
    Returns baseline-corrected segment with same shape.
    """
    baseline_mean = np.mean(erp_segment[baseline_indices, :], axis=0, keepdims=True)
    return erp_segment - baseline_mean


# =============================================================================
# ERP averaging and scoring
# =============================================================================



def _empty_interference_accumulators(
    erp_n_samples: int,
    n_channels: int,
    score_indices: np.ndarray,
    fs: float,
) -> dict[str, Any]:
    """Create online accumulators for constructive/destructive interference."""
    score_len = int(len(score_indices))
    freq = np.fft.rfftfreq(score_len, d=1.0 / fs)
    band_names = np.array([b[2] for b in PHASE_LOCKING_BANDS], dtype=object)

    def one_condition() -> dict[str, Any]:
        return {
            "sum_norm_full": np.zeros(n_channels, dtype=np.float64),
            "sum_norm_score": np.zeros(n_channels, dtype=np.float64),
            "sum_unit_score": np.zeros((score_len, n_channels), dtype=np.float64),
            "sum_fft_score": np.zeros((len(freq), n_channels), dtype=np.complex128),
            "sum_fft_power_score": np.zeros((len(freq), n_channels), dtype=np.float64),
            "sum_phase_score": np.zeros((len(PHASE_LOCKING_BANDS), score_len, n_channels), dtype=np.complex128),
        }

    return {
        "animate": one_condition(),
        "inanimate": one_condition(),
        "interference_freq_hz": freq.astype(np.float32),
        "phase_band_names": band_names,
    }


def _update_interference_accumulators(
    acc: dict[str, Any],
    condition_key: str,
    erp_segment: np.ndarray,
    score_indices: np.ndarray,
    fs: float,
) -> None:
    """
    Update online interference statistics for one trial.

    erp_segment shape: time x channels, already filtered and baseline-corrected.
    """
    if not COMPUTE_INTERFERENCE_METRICS:
        return

    cond = acc[condition_key]
    score_segment = erp_segment[score_indices, :]

    # Trial energy/norm statistics. These are enough to compare the size of the
    # averaged ERP to the average size of individual trial waveforms.
    full_norm = np.sqrt(np.sum(erp_segment ** 2, axis=0))
    score_norm = np.sqrt(np.sum(score_segment ** 2, axis=0))
    cond["sum_norm_full"] += full_norm
    cond["sum_norm_score"] += score_norm

    if COMPUTE_PAIRWISE_ALIGNMENT:
        # Online identity for mean pairwise cosine:
        #   sum_{i<j} u_i^T u_j = (||sum_i u_i||^2 - n) / 2
        # where u_i are unit-normalized trial waveforms for one channel.
        safe = score_norm > EPS
        unit = np.zeros_like(score_segment, dtype=np.float64)
        unit[:, safe] = score_segment[:, safe] / score_norm[None, safe]
        cond["sum_unit_score"] += unit

    if COMPUTE_SPECTRAL_INTERFERENCE:
        fft_score = np.fft.rfft(score_segment, axis=0)
        cond["sum_fft_score"] += fft_score
        cond["sum_fft_power_score"] += np.abs(fft_score) ** 2

    if COMPUTE_PHASE_LOCKING:
        nyquist = fs / 2.0
        for band_idx, (lo, hi, _name) in enumerate(PHASE_LOCKING_BANDS):
            if not (0 < lo < hi < nyquist * 0.98):
                continue
            # If the user already low-passed the data below this band, this PLV
            # will not be meaningful. We still compute it for consistency, but
            # the metadata records the filter settings.
            sos = signal.butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
            padlen = 3 * (2 * sos.shape[0] + 1)
            if erp_segment.shape[0] <= padlen:
                continue
            band_sig = signal.sosfiltfilt(sos, erp_segment, axis=0)
            analytic = signal.hilbert(band_sig, axis=0)
            phase_unit = analytic / (np.abs(analytic) + EPS)
            cond["sum_phase_score"][band_idx] += phase_unit[score_indices, :]


def _finalize_condition_interference(
    cond_acc: dict[str, Any],
    mean_t_ch: np.ndarray,
    sumsq_t_ch: np.ndarray,
    n: int,
    score_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Convert online accumulators into per-channel metrics."""
    if n <= 0:
        raise ValueError("Cannot finalize interference metrics with n <= 0")

    score_mean = mean_t_ch[score_indices, :]
    score_sumsq = sumsq_t_ch[score_indices, :]

    # Full-window metrics.
    mean_norm_full = np.sqrt(np.sum(mean_t_ch ** 2, axis=0))
    mean_trial_norm_full = cond_acc["sum_norm_full"] / n
    mean_trial_power_full = np.sum(sumsq_t_ch / n, axis=0)
    mean_power_full = np.sum(mean_t_ch ** 2, axis=0)

    # Score-window metrics.
    mean_norm_score = np.sqrt(np.sum(score_mean ** 2, axis=0))
    mean_trial_norm_score = cond_acc["sum_norm_score"] / n
    mean_trial_power_score = np.sum(score_sumsq / n, axis=0)
    mean_power_score = np.sum(score_mean ** 2, axis=0)

    out = {
        # Constructive interference ratio: how much single-trial energy survives
        # in the average waveform. Near 1 => coherent; near 0 => cancellation.
        "coherence_power_full": mean_power_full / (mean_trial_power_full + EPS),
        "coherence_power_score": mean_power_score / (mean_trial_power_score + EPS),
        # Amplitude version of the same idea.
        "coherence_amplitude_full": mean_norm_full / (mean_trial_norm_full + EPS),
        "coherence_amplitude_score": mean_norm_score / (mean_trial_norm_score + EPS),
        # Destructive interference index: 0 => little cancellation, 1 => strong cancellation.
        "cancellation_index_full": 1.0 - (mean_norm_full / (mean_trial_norm_full + EPS)),
        "cancellation_index_score": 1.0 - (mean_norm_score / (mean_trial_norm_score + EPS)),
        "mean_trial_norm_full": mean_trial_norm_full,
        "mean_trial_norm_score": mean_trial_norm_score,
        "mean_erp_norm_full": mean_norm_full,
        "mean_erp_norm_score": mean_norm_score,
    }

    if COMPUTE_PAIRWISE_ALIGNMENT:
        if n > 1:
            sum_unit = cond_acc["sum_unit_score"]
            # shape: channels
            sum_unit_norm2 = np.sum(sum_unit ** 2, axis=0)
            out["pairwise_cosine_score"] = (sum_unit_norm2 - n) / (n * (n - 1) + EPS)
        else:
            out["pairwise_cosine_score"] = np.full(mean_t_ch.shape[1], np.nan, dtype=np.float64)

    if COMPUTE_SPECTRAL_INTERFERENCE:
        mean_fft = cond_acc["sum_fft_score"] / n
        mean_fft_power = cond_acc["sum_fft_power_score"] / n
        spectral = (np.abs(mean_fft) ** 2) / (mean_fft_power + EPS)
        # Return channels x frequencies for consistency with ERP maps.
        out["spectral_coherence_score"] = spectral.T.astype(np.float32)

    if COMPUTE_PHASE_LOCKING:
        plv_time = np.abs(cond_acc["sum_phase_score"] / n)  # bands x score_time x channels
        plv_score = np.mean(plv_time, axis=1).T  # channels x bands
        out["plv_score_by_band"] = plv_score.astype(np.float32)

    return {k: np.asarray(v) for k, v in out.items()}


def _add_interference_outputs(
    result: dict[str, Any],
    acc: dict[str, Any],
    sum_animate: np.ndarray,
    sum_inanimate: np.ndarray,
    sumsq_animate: np.ndarray,
    sumsq_inanimate: np.ndarray,
    n_animate: int,
    n_inanimate: int,
    score_indices: np.ndarray,
) -> None:
    """Attach finalized interference metrics to the ERP output dictionary."""
    if not COMPUTE_INTERFERENCE_METRICS:
        return

    mean_a = sum_animate / max(n_animate, 1)
    mean_b = sum_inanimate / max(n_inanimate, 1)

    a_metrics = _finalize_condition_interference(
        cond_acc=acc["animate"],
        mean_t_ch=mean_a,
        sumsq_t_ch=sumsq_animate,
        n=n_animate,
        score_indices=score_indices,
    )
    b_metrics = _finalize_condition_interference(
        cond_acc=acc["inanimate"],
        mean_t_ch=mean_b,
        sumsq_t_ch=sumsq_inanimate,
        n=n_inanimate,
        score_indices=score_indices,
    )

    for key, value in a_metrics.items():
        result[f"animate_{key}"] = value.astype(np.float32) if np.issubdtype(value.dtype, np.floating) else value
    for key, value in b_metrics.items():
        result[f"inanimate_{key}"] = value.astype(np.float32) if np.issubdtype(value.dtype, np.floating) else value

    # Direct contrasts: positive values mean animate has more constructive
    # alignment / less cancellation than inanimate.
    for suffix in [
        "coherence_power_full",
        "coherence_power_score",
        "coherence_amplitude_full",
        "coherence_amplitude_score",
        "pairwise_cosine_score",
    ]:
        ak = f"animate_{suffix}"
        bk = f"inanimate_{suffix}"
        if ak in result and bk in result:
            result[f"difference_{suffix}"] = (result[ak] - result[bk]).astype(np.float32)

    for suffix in ["cancellation_index_full", "cancellation_index_score"]:
        ak = f"animate_{suffix}"
        bk = f"inanimate_{suffix}"
        if ak in result and bk in result:
            # Positive means inanimate cancels more than animate.
            result[f"inanimate_minus_animate_{suffix}"] = (result[bk] - result[ak]).astype(np.float32)

    if COMPUTE_SPECTRAL_INTERFERENCE:
        result["interference_freq_hz"] = acc["interference_freq_hz"]
        result["difference_spectral_coherence_score"] = (
            result["animate_spectral_coherence_score"] - result["inanimate_spectral_coherence_score"]
        ).astype(np.float32)

    if COMPUTE_PHASE_LOCKING:
        result["phase_band_names"] = acc["phase_band_names"]
        result["difference_plv_score_by_band"] = (
            result["animate_plv_score_by_band"] - result["inanimate_plv_score_by_band"]
        ).astype(np.float32)
def compute_streaming_erp_maps(
    lfp: xr.DataArray,
    time_dim: str,
    channel_dim: str,
    times: np.ndarray,
    presentations: pd.DataFrame,
    y: np.ndarray,
    geom: dict[str, Any],
    fs: float,
    n_channels: int,
    global_job_label: str,
) -> dict[str, np.ndarray | int]:
    n_presentations = len(presentations)
    erp_n_samples = int(geom["erp_n_samples"])
    padded_n_samples = int(geom["padded_n_samples"])
    erp_start_idx = int(geom["erp_start_idx"])
    baseline_indices = np.asarray(geom["baseline_indices"], dtype=int)
    score_indices = np.asarray(geom["score_indices"], dtype=int)

    sum_animate = np.zeros((erp_n_samples, n_channels), dtype=np.float64)
    sum_inanimate = np.zeros((erp_n_samples, n_channels), dtype=np.float64)
    sumsq_animate = np.zeros((erp_n_samples, n_channels), dtype=np.float64)
    sumsq_inanimate = np.zeros((erp_n_samples, n_channels), dtype=np.float64)

    interference_acc = _empty_interference_accumulators(
        erp_n_samples=erp_n_samples,
        n_channels=n_channels,
        score_indices=score_indices,
        fs=fs,
    )

    n_animate = 0
    n_inanimate = 0

    starts = presentations["_stim_start_time"].to_numpy(dtype=float)

    print("\nStreaming ERP averaging + interference metrics")
    print("No raw trial tensor will be saved.")
    print(f"ERP map shape per class: channels x time = ({n_channels}, {erp_n_samples})")
    print(f"Interference metrics enabled: {COMPUTE_INTERFERENCE_METRICS}")
    print(f"  pairwise alignment:       {COMPUTE_PAIRWISE_ALIGNMENT}")
    print(f"  spectral interference:    {COMPUTE_SPECTRAL_INTERFERENCE}")
    print(f"  phase-locking value:      {COMPUTE_PHASE_LOCKING}")

    for i, (stim_start, label) in enumerate(zip(starts, y)):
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

        erp_segment = segment[erp_start_idx : erp_start_idx + erp_n_samples, :]
        erp_segment = baseline_correct_erp_segment(erp_segment, baseline_indices)

        if int(label) == 1:
            sum_animate += erp_segment
            sumsq_animate += erp_segment ** 2
            _update_interference_accumulators(
                acc=interference_acc,
                condition_key="animate",
                erp_segment=erp_segment,
                score_indices=score_indices,
                fs=fs,
            )
            n_animate += 1
        else:
            sum_inanimate += erp_segment
            sumsq_inanimate += erp_segment ** 2
            _update_interference_accumulators(
                acc=interference_acc,
                condition_key="inanimate",
                erp_segment=erp_segment,
                score_indices=score_indices,
                fs=fs,
            )
            n_inanimate += 1

        if (i + 1) % PRINT_EVERY_PRESENTATIONS == 0 or (i + 1) == n_presentations:
            print(f"[{global_job_label}] presentations done: {i + 1}/{n_presentations}")

    if n_animate == 0 or n_inanimate == 0:
        raise ValueError(f"Need both classes. Got n_animate={n_animate}, n_inanimate={n_inanimate}")

    # Return channels x time for natural plotting/indexing.
    erp_animate_t_ch = sum_animate / max(n_animate, 1)
    erp_inanimate_t_ch = sum_inanimate / max(n_inanimate, 1)

    # Standard error maps can be useful for visual sanity checks.
    var_animate = sumsq_animate / max(n_animate, 1) - erp_animate_t_ch ** 2
    var_inanimate = sumsq_inanimate / max(n_inanimate, 1) - erp_inanimate_t_ch ** 2
    var_animate = np.maximum(var_animate, 0.0)
    var_inanimate = np.maximum(var_inanimate, 0.0)

    sem_animate_t_ch = np.sqrt(var_animate / max(n_animate, 1))
    sem_inanimate_t_ch = np.sqrt(var_inanimate / max(n_inanimate, 1))

    erp_animate = erp_animate_t_ch.T.astype(np.float32)
    erp_inanimate = erp_inanimate_t_ch.T.astype(np.float32)
    sem_animate = sem_animate_t_ch.T.astype(np.float32)
    sem_inanimate = sem_inanimate_t_ch.T.astype(np.float32)

    result: dict[str, Any] = {
        "erp_animate": erp_animate,
        "erp_inanimate": erp_inanimate,
        "erp_difference": (erp_animate - erp_inanimate).astype(np.float32),
        "sem_animate": sem_animate,
        "sem_inanimate": sem_inanimate,
        "n_animate": int(n_animate),
        "n_inanimate": int(n_inanimate),
    }

    _add_interference_outputs(
        result=result,
        acc=interference_acc,
        sum_animate=sum_animate,
        sum_inanimate=sum_inanimate,
        sumsq_animate=sumsq_animate,
        sumsq_inanimate=sumsq_inanimate,
        n_animate=n_animate,
        n_inanimate=n_inanimate,
        score_indices=score_indices,
    )

    return result

def score_erp_maps(
    erp_animate: np.ndarray,
    erp_inanimate: np.ndarray,
    time_rel: np.ndarray,
    channel_ids: np.ndarray,
    erp_maps: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Simple discovery scores per channel.

    Interpretation:
    - animate_rms_score_window: size of average animate ERP in score window.
    - inanimate_rms_score_window: size of average inanimate ERP in score window.
    - difference_rms_score_window: size of animate - inanimate ERP in score window.
    - coherence_power_score: fraction of single-trial power surviving in average ERP.
    - cancellation_index_score: 1 - amplitude coherence; larger means more cancellation.
    - pairwise_cosine_score: average trial-to-trial waveform cosine in score window.
    - PLV band metrics: phase alignment in each frequency band.

    These are not p-values. They are goblin metal detectors.
    """
    score_mask = (time_rel >= ERP_SCORE_START) & (time_rel <= ERP_SCORE_END)
    if score_mask.sum() < 2:
        raise ValueError("Score mask too small")

    a = erp_animate[:, score_mask]
    b = erp_inanimate[:, score_mask]
    d = a - b

    animate_rms = np.sqrt(np.mean(a ** 2, axis=1))
    inanimate_rms = np.sqrt(np.mean(b ** 2, axis=1))
    diff_rms = np.sqrt(np.mean(d ** 2, axis=1))
    animate_peak_abs = np.max(np.abs(a), axis=1)
    inanimate_peak_abs = np.max(np.abs(b), axis=1)
    diff_peak_abs = np.max(np.abs(d), axis=1)
    ratio = animate_rms / (inanimate_rms + EPS)

    rows = []
    for idx, ch in enumerate(channel_ids):
        row = {
            "channel_index": idx,
            "channel_id": int(ch) if np.issubdtype(np.asarray(channel_ids).dtype, np.integer) else str(ch),
            "animate_rms_score_window": float(animate_rms[idx]),
            "inanimate_rms_score_window": float(inanimate_rms[idx]),
            "difference_rms_score_window": float(diff_rms[idx]),
            "animate_peak_abs_score_window": float(animate_peak_abs[idx]),
            "inanimate_peak_abs_score_window": float(inanimate_peak_abs[idx]),
            "difference_peak_abs_score_window": float(diff_peak_abs[idx]),
            "animate_vs_inanimate_rms_ratio": float(ratio[idx]),
        }

        if erp_maps is not None and COMPUTE_INTERFERENCE_METRICS:
            scalar_keys = [
                "animate_coherence_power_full",
                "inanimate_coherence_power_full",
                "difference_coherence_power_full",
                "animate_coherence_power_score",
                "inanimate_coherence_power_score",
                "difference_coherence_power_score",
                "animate_coherence_amplitude_full",
                "inanimate_coherence_amplitude_full",
                "difference_coherence_amplitude_full",
                "animate_coherence_amplitude_score",
                "inanimate_coherence_amplitude_score",
                "difference_coherence_amplitude_score",
                "animate_cancellation_index_full",
                "inanimate_cancellation_index_full",
                "inanimate_minus_animate_cancellation_index_full",
                "animate_cancellation_index_score",
                "inanimate_cancellation_index_score",
                "inanimate_minus_animate_cancellation_index_score",
                "animate_pairwise_cosine_score",
                "inanimate_pairwise_cosine_score",
                "difference_pairwise_cosine_score",
                "animate_mean_trial_norm_score",
                "inanimate_mean_trial_norm_score",
                "animate_mean_erp_norm_score",
                "inanimate_mean_erp_norm_score",
            ]
            for key in scalar_keys:
                if key in erp_maps:
                    arr = np.asarray(erp_maps[key])
                    if arr.ndim == 1 and idx < arr.shape[0]:
                        row[key] = float(arr[idx])

            if "phase_band_names" in erp_maps:
                band_names = [str(x) for x in np.asarray(erp_maps["phase_band_names"], dtype=object)]
                for key_prefix in ["animate", "inanimate", "difference"]:
                    key = f"{key_prefix}_plv_score_by_band"
                    if key in erp_maps:
                        arr = np.asarray(erp_maps[key])
                        if arr.ndim == 2 and idx < arr.shape[0]:
                            for band_idx, band_name in enumerate(band_names):
                                row[f"{key}_{band_name}"] = float(arr[idx, band_idx])

            if "interference_freq_hz" in erp_maps:
                freq = np.asarray(erp_maps["interference_freq_hz"], dtype=float)
                band_defs = [(1, 4, "delta_1_4"), (4, 8, "theta_4_8"), (8, 12, "alpha_8_12"), (13, 30, "beta_13_30"), (30, 40, "low_gamma_30_40")]
                for key_prefix in ["animate", "inanimate", "difference"]:
                    key = f"{key_prefix}_spectral_coherence_score"
                    if key in erp_maps:
                        arr = np.asarray(erp_maps[key])  # channels x freqs
                        if arr.ndim == 2 and idx < arr.shape[0]:
                            for lo, hi, band_name in band_defs:
                                mask = (freq >= lo) & (freq < hi)
                                if mask.any():
                                    row[f"{key}_{band_name}_mean"] = float(np.nanmean(arr[idx, mask]))

        rows.append(row)

    df = pd.DataFrame(rows)

    # Ranking: prioritize channels where animate has stronger coherent/constructive
    # alignment, then fall back to the original ERP difference score.
    sort_cols = []
    for col in [
        "difference_coherence_power_score",
        "difference_pairwise_cosine_score",
        "difference_rms_score_window",
        "animate_rms_score_window",
    ]:
        if col in df.columns:
            sort_cols.append(col)

    df = df.sort_values(sort_cols, ascending=False).reset_index(drop=True)
    return df

def summarize_probe_scores(channel_scores: pd.DataFrame) -> dict[str, Any]:
    top = channel_scores.iloc[0].to_dict()
    return {
        "best_channel_index": int(top["channel_index"]),
        "best_channel_id": top["channel_id"],
        "best_difference_rms_score_window": float(top["difference_rms_score_window"]),
        "best_animate_rms_score_window": float(top["animate_rms_score_window"]),
        "best_animate_peak_abs_score_window": float(top["animate_peak_abs_score_window"]),
        "median_difference_rms_score_window": float(channel_scores["difference_rms_score_window"].median()),
        "median_animate_rms_score_window": float(channel_scores["animate_rms_score_window"].median()),
        "n_channels_scored": int(len(channel_scores)),
    }


# =============================================================================
# Plotting
# =============================================================================

def robust_vlim(*arrays: np.ndarray, q: float = 99.0) -> float:
    vals = []
    for arr in arrays:
        x = np.asarray(arr)
        x = x[np.isfinite(x)]
        if x.size:
            vals.append(np.percentile(np.abs(x), q))
    if not vals:
        return 1.0
    v = float(max(vals))
    return v if v > 0 else 1.0


def save_heatmap(path: Path, data_ch_time: np.ndarray, time_rel: np.ndarray, title: str, vlim: Optional[float] = None) -> None:
    if vlim is None:
        vlim = robust_vlim(data_ch_time)

    plt.figure(figsize=(10, 7))
    extent = [float(time_rel[0]), float(time_rel[-1]), data_ch_time.shape[0] - 1, 0]
    plt.imshow(data_ch_time, aspect="auto", extent=extent, vmin=-vlim, vmax=vlim)
    plt.axvline(0.0, linestyle="--", linewidth=1)
    plt.colorbar(label="baseline-corrected LFP")
    plt.xlabel("Time from stimulus onset (s)")
    plt.ylabel("Channel index")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_mean_waveform_plot(
    path: Path,
    erp_animate: np.ndarray,
    erp_inanimate: np.ndarray,
    time_rel: np.ndarray,
    best_channel_index: int,
) -> None:
    mean_a = erp_animate.mean(axis=0)
    mean_b = erp_inanimate.mean(axis=0)
    best_a = erp_animate[best_channel_index]
    best_b = erp_inanimate[best_channel_index]

    plt.figure(figsize=(10, 6))
    plt.plot(time_rel, mean_a, label="animate mean over channels")
    plt.plot(time_rel, mean_b, label="inanimate mean over channels")
    plt.plot(time_rel, best_a, label=f"animate best channel {best_channel_index}", alpha=0.75)
    plt.plot(time_rel, best_b, label=f"inanimate best channel {best_channel_index}", alpha=0.75)
    plt.axvline(0.0, linestyle="--", linewidth=1)
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Time from stimulus onset (s)")
    plt.ylabel("baseline-corrected LFP")
    plt.title("Average ERP waveforms")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_quicklook_plots(out_dir: Path, erp_maps: dict[str, np.ndarray], time_rel: np.ndarray, best_channel_index: int) -> None:
    erp_animate = np.asarray(erp_maps["erp_animate"])
    erp_inanimate = np.asarray(erp_maps["erp_inanimate"])
    erp_difference = np.asarray(erp_maps["erp_difference"])

    shared_vlim = robust_vlim(erp_animate, erp_inanimate)
    diff_vlim = robust_vlim(erp_difference)

    save_heatmap(
        out_dir / "quicklook_animate_map.png",
        erp_animate,
        time_rel,
        "Animate ERP map: channels x time",
        vlim=shared_vlim,
    )
    save_heatmap(
        out_dir / "quicklook_inanimate_map.png",
        erp_inanimate,
        time_rel,
        "Inanimate ERP map: channels x time",
        vlim=shared_vlim,
    )
    save_heatmap(
        out_dir / "quicklook_difference_map.png",
        erp_difference,
        time_rel,
        "Animate - inanimate ERP map: channels x time",
        vlim=diff_vlim,
    )
    save_mean_waveform_plot(
        out_dir / "quicklook_mean_waveforms.png",
        erp_animate,
        erp_inanimate,
        time_rel,
        best_channel_index=best_channel_index,
    )


# =============================================================================
# Saving
# =============================================================================

def save_job_outputs(
    out_dir: Path,
    session_id: int,
    probe_id: int,
    probe_name: str,
    erp_maps: dict[str, np.ndarray | int],
    channel_scores: pd.DataFrame,
    y: np.ndarray,
    image_indices: np.ndarray,
    presentation_ids: np.ndarray,
    channel_ids: np.ndarray,
    fs: float,
    geom: dict[str, Any],
    presentations: pd.DataFrame,
    extra_metadata: dict[str, Any],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    final_path = final_npz_path(out_dir)
    tmp_path = out_dir / "lfp_natural_scenes_animate_inanimate_erp_maps.tmp"

    time_rel = np.asarray(geom["time_rel"], dtype=np.float64)
    baseline_indices = np.asarray(geom["baseline_indices"], dtype=np.int64)
    score_indices = np.asarray(geom["score_indices"], dtype=np.int64)

    save_kwargs = dict(
        erp_animate=np.asarray(erp_maps["erp_animate"], dtype=np.float32),
        erp_inanimate=np.asarray(erp_maps["erp_inanimate"], dtype=np.float32),
        erp_difference=np.asarray(erp_maps["erp_difference"], dtype=np.float32),
        sem_animate=np.asarray(erp_maps["sem_animate"], dtype=np.float32),
        sem_inanimate=np.asarray(erp_maps["sem_inanimate"], dtype=np.float32),
        time_rel=time_rel,
        y=y,
        image_indices=image_indices,
        presentation_ids=presentation_ids,
        channel_ids=channel_ids,
        fs_lfp=float(fs),
        n_animate=int(erp_maps["n_animate"]),
        n_inanimate=int(erp_maps["n_inanimate"]),
        baseline_start=float(BASELINE_START),
        baseline_end=float(BASELINE_END),
        erp_score_start=float(ERP_SCORE_START),
        erp_score_end=float(ERP_SCORE_END),
        baseline_indices=baseline_indices,
        score_indices=score_indices,
        pre_time=float(PRE_TIME),
        post_time=float(POST_TIME),
        filter_pad_sec=float(FILTER_PAD_SEC),
        line_freq_hz=-1.0 if LINE_FREQ_HZ is None else float(LINE_FREQ_HZ),
        highpass_hz=-1.0 if HIGHPASS_HZ is None else float(HIGHPASS_HZ),
        lowpass_hz=-1.0 if LOWPASS_HZ is None else float(LOWPASS_HZ),
    )

    # Save all extra interference arrays into the NPZ as well. This keeps the
    # file self-contained while avoiding any raw trial tensor.
    base_npz_keys = set(save_kwargs.keys())
    for key, value in erp_maps.items():
        if key in base_npz_keys or key in {"n_animate", "n_inanimate"}:
            continue
        if isinstance(value, np.ndarray):
            if value.dtype == object:
                save_kwargs[key] = value.astype(str)
            else:
                save_kwargs[key] = value
        elif np.isscalar(value):
            save_kwargs[key] = value

    print(f"Saving ERP maps to temp file: {tmp_path}")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **save_kwargs)
    tmp_path.replace(final_path)

    presentations.to_csv(out_dir / "presentations_used.csv", index=True)
    channel_scores.to_csv(out_dir / "erp_channel_scores.csv", index=False)

    probe_summary = summarize_probe_scores(channel_scores)

    if SAVE_QUICKLOOK_PLOTS:
        save_quicklook_plots(
            out_dir=out_dir,
            erp_maps=erp_maps,
            time_rel=time_rel,
            best_channel_index=int(probe_summary["best_channel_index"]),
        )

    metadata = {
        "created_at": now_iso(),
        "session_id": int(session_id),
        "probe_id": int(probe_id),
        "probe_name": str(probe_name),
        "output_npz": str(final_path),
        "erp_animate_shape_channels_by_time": list(map(int, np.asarray(erp_maps["erp_animate"]).shape)),
        "erp_inanimate_shape_channels_by_time": list(map(int, np.asarray(erp_maps["erp_inanimate"]).shape)),
        "label_counts_inanimate_animate": np.bincount(y).astype(int).tolist(),
        "n_animate": int(erp_maps["n_animate"]),
        "n_inanimate": int(erp_maps["n_inanimate"]),
        "n_unique_images": int(len(np.unique(image_indices))),
        "n_presentations": int(len(presentations)),
        "n_channels": int(len(channel_ids)),
        "fs_lfp": float(fs),
        "pre_time": float(PRE_TIME),
        "post_time": float(POST_TIME),
        "baseline_start": float(BASELINE_START),
        "baseline_end": float(BASELINE_END),
        "erp_score_start": float(ERP_SCORE_START),
        "erp_score_end": float(ERP_SCORE_END),
        "line_freq_hz": None if LINE_FREQ_HZ is None else float(LINE_FREQ_HZ),
        "highpass_hz": None if HIGHPASS_HZ is None else float(HIGHPASS_HZ),
        "lowpass_hz": None if LOWPASS_HZ is None else float(LOWPASS_HZ),
        "interference_metrics": {
            "compute_interference_metrics": bool(COMPUTE_INTERFERENCE_METRICS),
            "compute_pairwise_alignment": bool(COMPUTE_PAIRWISE_ALIGNMENT),
            "compute_spectral_interference": bool(COMPUTE_SPECTRAL_INTERFERENCE),
            "compute_phase_locking": bool(COMPUTE_PHASE_LOCKING),
            "phase_locking_bands": [list(b) for b in PHASE_LOCKING_BANDS],
            "main_interpretation": "positive difference_coherence_power_score means animate waveforms add more constructively than inanimate",
        },
        "saved_npz_keys": sorted(list(save_kwargs.keys())),
        "channel_score_columns": list(channel_scores.columns),
        "probe_summary": probe_summary,
        "geometry": {
            k: v for k, v in geom.items() if k not in ["time_rel", "baseline_indices", "score_indices"]
        },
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
        "probe_summary": probe_summary,
    }

    with open(done_json_path(out_dir), "w") as f:
        json.dump(json_safe(done), f, indent=2)

    print(f"Saved ERP maps to: {final_path}")
    return probe_summary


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
    out_dir = job_output_dir(session_id, probe_id, probe_name)
    global_job_label = f"job {job_index}/{total_jobs_to_run} | session {session_id} | probe {probe_name}/{probe_id}"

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
            raise ValueError(f"Probe ID {probe_id} not found in session.probes for session {session_id}")

        print("Loading LFP handle...")
        lfp = session.get_lfp(probe_id)

        time_dim, channel_dim, times, channel_ids = get_lfp_time_and_channel_info(lfp)
        fs = infer_lfp_sampling_rate(session, probe_id, lfp)

        print(f"LFP dims: {lfp.dims}")
        print(f"LFP shape: {lfp.shape}")
        print(f"Time range: {times[0]:.3f} to {times[-1]:.3f} s")
        print(f"LFP sampling rate: {fs:.6f} Hz")
        print(f"Channels: {len(channel_ids)}")

        print("\nPreparing natural-scenes table")
        presentations = get_natural_scenes_presentations(session)
        presentations = add_stimulus_end_times(presentations)

        image_indices_all = presentations["frame"].to_numpy(dtype=int)
        if image_indices_all.max() >= len(image_labels):
            raise ValueError(f"Max frame={image_indices_all.max()} but image_labels length={len(image_labels)}")

        geom = compute_window_geometry(fs=fs)
        presentations = filter_valid_presentations_for_streaming(presentations, times=times, geom=geom)

        image_indices = presentations["frame"].to_numpy(dtype=int)
        presentation_ids = presentations.index.values
        y = image_labels[image_indices]

        print(f"Final presentations: {len(presentations)}")
        print(f"Unique images: {len(np.unique(image_indices))}")
        print(f"Label counts [inanimate, animate]: {np.bincount(y)}")

        erp_maps = compute_streaming_erp_maps(
            lfp=lfp,
            time_dim=time_dim,
            channel_dim=channel_dim,
            times=times,
            presentations=presentations,
            y=y,
            geom=geom,
            fs=fs,
            n_channels=len(channel_ids),
            global_job_label=global_job_label,
        )

        time_rel = np.asarray(geom["time_rel"], dtype=np.float64)
        channel_scores = score_erp_maps(
            erp_animate=np.asarray(erp_maps["erp_animate"]),
            erp_inanimate=np.asarray(erp_maps["erp_inanimate"]),
            time_rel=time_rel,
            channel_ids=channel_ids,
            erp_maps=erp_maps,
        )

        print("\nTop ERP channels")
        print(channel_scores.head(10).to_string(index=False))

        probe_row = {}
        if probe_id in session.probes.index:
            probe_row = session.probes.loc[probe_id].to_dict()

        extra_metadata = {
            "session_table_probe_row": probe_row,
            "stimulus_name": "natural_scenes",
        }

        probe_summary = save_job_outputs(
            out_dir=out_dir,
            session_id=session_id,
            probe_id=probe_id,
            probe_name=probe_name,
            erp_maps=erp_maps,
            channel_scores=channel_scores,
            y=y,
            image_indices=image_indices,
            presentation_ids=presentation_ids,
            channel_ids=channel_ids,
            fs=fs,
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
            "n_presentations": int(len(presentations)),
            "n_channels": int(len(channel_ids)),
            **probe_summary,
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
            "error_type": type(e).__name__,
            "error": str(e),
            "traceback_tail": traceback.format_exc()[-2000:],
        }


# =============================================================================
# Parallel worker helpers
# =============================================================================

def run_one_job_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Top-level worker function for ProcessPoolExecutor.

    We deliberately create the Allen cache inside the worker because Allen cache,
    sessions, xarray handles, and HDF5-backed objects are not reliably picklable
    or fork-safe. This is a little more setup per job, but much safer.
    """
    try:
        # Keep numeric worker threads bounded even under spawn.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

        cache = EcephysProjectCache.from_warehouse(manifest=MANIFEST_PATH)
        return run_one_job(
            cache=cache,
            image_labels=np.asarray(payload["image_labels"], dtype=np.int64),
            session_id=int(payload["session_id"]),
            probe_id=int(payload["probe_id"]),
            probe_name=str(payload["probe_name"]),
            job_index=int(payload["job_index"]),
            total_jobs_to_run=int(payload["total_jobs_to_run"]),
        )
    except Exception as e:
        # This catches worker-level failures before run_one_job gets to write
        # an ERROR.json, e.g. cache construction failures. Write an ERROR.json
        # anyway so the failure is visible inside the job folder.
        session_id = int(payload.get("session_id", -1))
        probe_id = int(payload.get("probe_id", -1))
        probe_name = str(payload.get("probe_name", "unknown"))
        out_dir = job_output_dir(session_id, probe_id, probe_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        err = {
            "status": "error",
            "created_at": now_iso(),
            "session_id": session_id,
            "probe_id": probe_id,
            "probe_name": probe_name,
            "error_type": f"Worker-level {type(e).__name__}",
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        }
        with open(error_json_path(out_dir), "w") as f:
            json.dump(json_safe(err), f, indent=2)
        return {
            "session_id": session_id,
            "probe_id": probe_id,
            "probe_name": probe_name,
            "status": "error",
            "out_dir": str(out_dir),
            "error_type": err["error_type"],
            "error": err["error_message"],
            "traceback_tail": err["traceback"][-2000:],
        }


def write_progress_outputs(results: list[dict[str, Any]], n_to_run: int) -> None:
    """Write progress CSVs from the master process only."""
    results_df = pd.DataFrame(results)
    results_path = OUTPUT_ROOT / "run_results_so_far.csv"
    results_df.to_csv(results_path, index=False)

    scored = results_df[results_df["status"] == "done"].copy() if "status" in results_df.columns else pd.DataFrame()
    if len(scored) and "best_difference_rms_score_window" in scored.columns:
        scored = scored.sort_values(
            ["best_difference_rms_score_window", "best_animate_rms_score_window"],
            ascending=False,
        )
        scored.to_csv(OUTPUT_ROOT / "erp_probe_ranking_so_far.csv", index=False)

    n_done = int((results_df["status"] == "done").sum()) if "status" in results_df.columns else 0
    n_skipped = int((results_df["status"] == "skipped_done").sum()) if "status" in results_df.columns else 0
    n_error = int((results_df["status"] == "error").sum()) if "status" in results_df.columns else 0

    print("\n" + "-" * 80)
    print("MASTER PROGRESS UPDATE")
    print("-" * 80)
    print(f"Finished this run: {len(results_df)}/{n_to_run}")
    print(f"Successful:         {n_done}")
    print(f"Skipped:            {n_skipped}")
    print(f"Errors:             {n_error}")
    print(f"Left to run:        {n_to_run - len(results_df)}")
    print(f"Results table:      {results_path}")


def run_jobs_serial(cache: EcephysProjectCache, image_labels: np.ndarray, jobs_to_run: pd.DataFrame, n_to_run: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for idx, row in jobs_to_run.iterrows():
        job_index = idx + 1
        print("\n" + "#" * 80)
        print(f"MASTER PROGRESS: starting job {job_index}/{n_to_run}; left after this: {n_to_run - job_index}")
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
        write_progress_outputs(results, n_to_run)

    return results


def run_jobs_parallel(image_labels: np.ndarray, jobs_to_run: pd.DataFrame, n_to_run: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    max_workers = max(1, int(MAX_WORKERS))
    print("\n" + "=" * 80)
    print("Parallel execution")
    print("=" * 80)
    print(f"MAX_WORKERS: {max_workers}")
    print("Parallel unit: one session/probe job per process")
    print("Tip: set ERP_MAX_WORKERS=1 for serial, 2-4 for cautious parallel runs.")

    payloads = []
    for idx, row in jobs_to_run.iterrows():
        payloads.append(
            {
                "image_labels": image_labels,
                "session_id": int(row["session_id"]),
                "probe_id": int(row["probe_id"]),
                "probe_name": str(row["probe_name"]),
                "job_index": int(idx + 1),
                "total_jobs_to_run": int(n_to_run),
            }
        )

    ctx = mp.get_context(MP_START_METHOD)
    print(f"Multiprocessing start method: {MP_START_METHOD}")

    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        future_to_payload = {ex.submit(run_one_job_worker, payload): payload for payload in payloads}

        for future in as_completed(future_to_payload):
            payload = future_to_payload[future]
            try:
                result = future.result()
            except Exception as e:
                result = {
                    "session_id": int(payload["session_id"]),
                    "probe_id": int(payload["probe_id"]),
                    "probe_name": str(payload["probe_name"]),
                    "status": "error",
                    "out_dir": str(job_output_dir(
                        int(payload["session_id"]),
                        int(payload["probe_id"]),
                        str(payload["probe_name"]),
                    )),
                    "error_type": f"Future-level {type(e).__name__}",
                    "error": str(e),
                    "traceback_tail": traceback.format_exc()[-2000:],
                }

            results.append(result)
            print("\n" + "#" * 80)
            print(
                "MASTER RECEIVED RESULT: "
                f"{len(results)}/{n_to_run} | "
                f"session {result.get('session_id')} | "
                f"probe {result.get('probe_name')}/{result.get('probe_id')} | "
                f"status={result.get('status')}"
            )
            print("#" * 80)
            if result.get("status") == "error":
                print(f"ERROR TYPE: {result.get('error_type')}")
                print(f"ERROR MSG:  {result.get('error')}")
                print(f"ERROR JSON: {Path(result.get('out_dir', '.')) / 'ERROR.json'}")
            write_progress_outputs(results, n_to_run)

    return results


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print("=" * 80)
    print("Allen Neuropixels LFP animate/inanimate ERP map pipeline")
    print("=" * 80)
    print(f"Started at: {now_iso()}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"ViT logits: {VIT_LOGITS_PATH}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"ERP window: -{PRE_TIME:.3f}s to +{POST_TIME:.3f}s")
    print(f"Baseline: {BASELINE_START:.3f}s to {BASELINE_END:.3f}s")
    print(f"Score window: {ERP_SCORE_START:.3f}s to {ERP_SCORE_END:.3f}s")
    print("Raw trial tensor saving: DISABLED")
    print(f"MAX_WORKERS: {MAX_WORKERS}")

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

    results: list[dict[str, Any]] = []

    # Goblin seatbelt: first run one job in the master process. If the code has a
    # systematic bug, this reveals the real exception immediately instead of
    # hiding it behind a wall of parallel failures.
    if int(MAX_WORKERS) > 1 and int(SMOKE_TEST_FIRST) == 1 and len(jobs_to_run) > 0:
        print("\n" + "=" * 80)
        print("Smoke test: running first pending job serially before parallel pool")
        print("=" * 80)
        first = jobs_to_run.iloc[0]
        smoke_result = run_one_job(
            cache=cache,
            image_labels=image_labels,
            session_id=int(first["session_id"]),
            probe_id=int(first["probe_id"]),
            probe_name=str(first["probe_name"]),
            job_index=1,
            total_jobs_to_run=n_to_run,
        )
        results.append(smoke_result)
        write_progress_outputs(results, n_to_run)

        if smoke_result.get("status") == "error":
            print("\nSMOKE TEST FAILED")
            print(f"ERROR TYPE: {smoke_result.get('error_type')}")
            print(f"ERROR MSG:  {smoke_result.get('error')}")
            print(f"ERROR JSON: {Path(smoke_result.get('out_dir', '.')) / 'ERROR.json'}")
            if int(ABORT_IF_SMOKE_TEST_FAILS) == 1:
                print("Aborting before launching parallel workers. Fix this first, then rerun.")
                final_results = pd.DataFrame(results)
                final_results.to_csv(OUTPUT_ROOT / "run_results_final.csv", index=False)
                return

        # Remove the smoke-tested job from the parallel queue regardless of result.
        jobs_to_run = jobs_to_run.iloc[1:].reset_index(drop=True)

    if len(jobs_to_run) == 0:
        pass
    elif int(MAX_WORKERS) <= 1:
        results.extend(run_jobs_serial(
            cache=cache,
            image_labels=image_labels,
            jobs_to_run=jobs_to_run,
            n_to_run=n_to_run,
        ))
    else:
        # Do not pass the cache object into subprocesses. Each worker builds its
        # own cache/session handle inside run_one_job_worker.
        results.extend(run_jobs_parallel(
            image_labels=image_labels,
            jobs_to_run=jobs_to_run,
            n_to_run=n_to_run,
        ))

    final_results = pd.DataFrame(results)
    final_results_path = OUTPUT_ROOT / "run_results_final.csv"
    final_results.to_csv(final_results_path, index=False)

    scored = final_results[final_results["status"] == "done"].copy()
    if len(scored) and "best_difference_rms_score_window" in scored.columns:
        scored = scored.sort_values(
            ["best_difference_rms_score_window", "best_animate_rms_score_window"],
            ascending=False,
        )
        scored.to_csv(OUTPUT_ROOT / "erp_probe_ranking_final.csv", index=False)

    final_job_status = summarize_jobs_with_done_status(jobs)
    final_job_status_path = OUTPUT_ROOT / "job_status_final.csv"
    final_job_status.to_csv(final_job_status_path, index=False)

    print("\n" + "=" * 80)
    print("MASTER PIPELINE COMPLETE")
    print("=" * 80)
    print(f"Finished at:          {now_iso()}")
    print(f"Final results table:  {final_results_path}")
    print(f"Final job status:     {final_job_status_path}")
    if len(scored):
        print(f"Final ERP ranking:    {OUTPUT_ROOT / 'erp_probe_ranking_final.csv'}")
    print(f"Total candidate jobs: {n_total}")
    print(f"Already done before:  {n_done_existing}")
    print(f"Attempted this run:   {len(final_results)}")
    print(f"Done after run:       {int(final_job_status['done'].sum())}")


if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    elapsed = end_time - start_time
    print("\n" + "=" * 80)
    print(f"Total elapsed time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    print("=" * 80)
