#!/usr/bin/env python3
"""
Cluster Neuropixels LFP channels during natural_scenes.

Core idea:
    Nearby LFP channels are autocorrelated / co-vary.
    We exploit this by clustering channels based on their correlation profiles.

For each session/probe:
    1. Load LFP.
    2. Restrict to natural_scenes presentation windows.
    3. Sample timepoints from those windows.
    4. Robust-zscore each channel.
    5. Compute channel x channel correlation matrix.
    6. Cluster channels using KMeans.
    7. Automatically choose K using silhouette score.
    8. Check whether clusters are contiguous along probe depth.
    9. Save results and timing.

Output:
    output_dir/channel_clustering_natural_scenes/
        session_<ID>/
            probe_<ID>_channel_clusters.npz
            probe_<ID>_channel_clusters.csv
            probe_<ID>_summary.json
        all_probe_cluster_summary.csv
"""

from __future__ import annotations

import os
import json
import time
import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)


# ---------------------------------------------------------------------
# User entrypoint defaults
# ---------------------------------------------------------------------

DEFAULT_OUTPUT_DIR = "/media/maria/notsudata/AllenNeuropixels"
DOWNLOAD_COMPLETE_DATASET = True


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def robust_zscore(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Robust z-score over time for each channel.

    X shape:
        timepoints x channels
    """
    med = np.nanmedian(X, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(X - med), axis=0, keepdims=True)
    scale = 1.4826 * mad
    scale = np.where(scale < eps, eps, scale)
    return (X - med) / scale


def find_natural_scenes_presentations(stimulus_presentations: pd.DataFrame) -> pd.DataFrame:
    """
    Return rows corresponding to natural_scenes.

    Allen tables usually have a stimulus_name column.
    We keep this slightly defensive because metadata can be fiddly.
    """
    df = stimulus_presentations.copy()

    if "stimulus_name" not in df.columns:
        raise ValueError(
            "stimulus_presentations has no 'stimulus_name' column. "
            f"Columns found: {list(df.columns)}"
        )

    ns = df[df["stimulus_name"].astype(str).str.contains("natural_scenes", case=False, na=False)]

    if len(ns) == 0:
        # Sometimes exact names may differ slightly.
        possible = sorted(df["stimulus_name"].dropna().astype(str).unique())
        raise ValueError(
            "No natural_scenes presentations found. "
            f"Available stimulus_name values include: {possible[:30]}"
        )

    ns = ns.sort_values("start_time").reset_index(drop=True)
    return ns


def sample_lfp_from_intervals(
    lfp,
    intervals: pd.DataFrame,
    start_offset: float = 0.0,
    max_window_s: float = 0.25,
    max_presentations: int | None = 400,
    samples_per_presentation: int = 20,
    random_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample LFP timepoints from natural_scenes presentation intervals.

    Parameters
    ----------
    lfp:
        xarray DataArray returned by session.get_lfp(probe_id).
        Usually dims are ("time", "channel").
    intervals:
        Natural scenes stimulus presentations.
    start_offset:
        Seconds after stimulus onset to begin sampling.
    max_window_s:
        Maximum seconds after start_offset to include.
        Should stay within the image presentation, avoiding overflow into next stimulus.
    max_presentations:
        If not None, randomly subsample this many presentations.
    samples_per_presentation:
        Number of LFP samples to take from each presentation window.
    random_seed:
        RNG seed.

    Returns
    -------
    X:
        sampled LFP, shape timepoints x channels
    channel_ids:
        channel ids from LFP
    channel_positions:
        channel order positions, fallback to 0..C-1
    """
    rng = np.random.default_rng(random_seed)

    # Allen LFP is usually xarray with dims time x channel.
    if "time" not in lfp.dims:
        raise ValueError(f"LFP object has no 'time' dimension. dims={lfp.dims}")

    channel_dim_candidates = [d for d in lfp.dims if d != "time"]
    if len(channel_dim_candidates) != 1:
        raise ValueError(f"Could not infer channel dimension from dims={lfp.dims}")

    channel_dim = channel_dim_candidates[0]

    times = np.asarray(lfp["time"].values)
    channel_ids = np.asarray(lfp[channel_dim].values)

    if max_presentations is not None and len(intervals) > max_presentations:
        chosen = rng.choice(len(intervals), size=max_presentations, replace=False)
        intervals = intervals.iloc[np.sort(chosen)].reset_index(drop=True)

    X_chunks = []

    for _, row in intervals.iterrows():
        start = float(row["start_time"]) + start_offset

        if "stop_time" in intervals.columns and pd.notna(row["stop_time"]):
            stop_from_table = float(row["stop_time"])
        elif "duration" in intervals.columns and pd.notna(row["duration"]):
            stop_from_table = float(row["start_time"]) + float(row["duration"])
        else:
            stop_from_table = float(row["start_time"]) + max_window_s

        stop = min(start + max_window_s, stop_from_table)

        if stop <= start:
            continue

        left = np.searchsorted(times, start, side="left")
        right = np.searchsorted(times, stop, side="right")

        if right <= left + 1:
            continue

        available = np.arange(left, right)

        if len(available) > samples_per_presentation:
            idx = rng.choice(available, size=samples_per_presentation, replace=False)
            idx = np.sort(idx)
        else:
            idx = available

        # xarray indexing by integer position
        snippet = lfp.isel(time=idx).values

        # Ensure shape is time x channel
        if snippet.shape[0] != len(idx):
            snippet = np.moveaxis(snippet, lfp.dims.index("time"), 0)

        X_chunks.append(np.asarray(snippet, dtype=np.float32))

    if len(X_chunks) == 0:
        raise ValueError("No LFP samples were extracted from natural_scenes intervals.")

    X = np.concatenate(X_chunks, axis=0)

    # Remove timepoints with non-finite values.
    finite_rows = np.isfinite(X).all(axis=1)
    X = X[finite_rows]

    if X.shape[0] < 10:
        raise ValueError(f"Too few valid sampled LFP timepoints: {X.shape[0]}")

    channel_positions = np.arange(len(channel_ids))

    return X, channel_ids, channel_positions


def get_channel_depth_table(session, probe_id, lfp_channel_ids: np.ndarray) -> pd.DataFrame:
    """
    Build a table containing channel_id and approximate probe depth.

    We try to use session.channels if possible.
    If needed, we fall back to LFP order.
    """
    rows = []

    channels = getattr(session, "channels", None)

    if channels is not None and isinstance(channels, pd.DataFrame):
        ch = channels.copy()

        # channel id may be index
        ch = ch.reset_index().rename(columns={"index": "channel_id_from_index"})

        possible_id_cols = [
            "id",
            "channel_id",
            "ecephys_channel_id",
            "channel_id_from_index",
        ]

        id_col = None
        for c in possible_id_cols:
            if c in ch.columns:
                if set(lfp_channel_ids).intersection(set(ch[c].values)):
                    id_col = c
                    break

        possible_depth_cols = [
            "probe_vertical_position",
            "probe_horizontal_position",
            "anterior_posterior_ccf_coordinate",
            "dorsal_ventral_ccf_coordinate",
        ]

        depth_col = None
        for c in possible_depth_cols:
            if c in ch.columns:
                depth_col = c
                break

        if id_col is not None:
            ch = ch[ch[id_col].isin(lfp_channel_ids)].copy()
            ch = ch.rename(columns={id_col: "channel_id"})

            if depth_col is not None:
                ch = ch.rename(columns={depth_col: "depth"})
                out = ch[["channel_id", "depth"]].drop_duplicates("channel_id")
            else:
                out = ch[["channel_id"]].drop_duplicates("channel_id")
                out["depth"] = np.arange(len(out))

            # Preserve LFP channel order, but attach depth if available.
            out = pd.DataFrame({"channel_id": lfp_channel_ids}).merge(
                out, on="channel_id", how="left"
            )
            out["lfp_order"] = np.arange(len(out))
            out["depth"] = out["depth"].fillna(out["lfp_order"])
            return out

    # Fallback
    return pd.DataFrame(
        {
            "channel_id": lfp_channel_ids,
            "lfp_order": np.arange(len(lfp_channel_ids)),
            "depth": np.arange(len(lfp_channel_ids)),
        }
    )


def compute_correlation_features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute channel correlation matrix and return each channel's correlation profile.

    X shape:
        timepoints x channels

    Returns
    -------
    features:
        channels x channels
    corr:
        channels x channels
    """
    Xz = robust_zscore(X)

    # Remove channels with almost no variance after robust scaling.
    # Keep shape unchanged by relying on nan_to_num.
    Xz = np.nan_to_num(Xz, nan=0.0, posinf=0.0, neginf=0.0)

    corr = np.corrcoef(Xz, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    # Make diagonal informative but not dominant.
    np.fill_diagonal(corr, 1.0)

    features = corr.copy()

    # Standardize features before KMeans.
    features = StandardScaler().fit_transform(features)

    return features, corr


def choose_k_and_cluster(
    features: np.ndarray,
    min_k: int = 2,
    max_k: int = 20,
    random_seed: int = 0,
    n_init: int = 20,
) -> dict:
    """
    Automatically choose K using silhouette score.

    Returns:
        dict with best_k, labels, silhouette_scores.
    """
    n_channels = features.shape[0]

    max_k = min(max_k, n_channels - 1)
    min_k = max(min_k, 2)

    if max_k < min_k:
        labels = np.zeros(n_channels, dtype=int)
        return {
            "best_k": 1,
            "labels": labels,
            "silhouette_scores": {},
            "best_silhouette": np.nan,
        }

    scores = {}
    best_score = -np.inf
    best_k = None
    best_labels = None

    for k in range(min_k, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=random_seed,
            n_init=n_init,
            algorithm="lloyd",
        )
        labels = model.fit_predict(features)

        # silhouette_score requires at least 2 labels and fewer labels than samples.
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= n_channels:
            score = np.nan
        else:
            score = silhouette_score(features, labels)

        scores[k] = float(score) if np.isfinite(score) else np.nan

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_k = k
            best_labels = labels.copy()

    if best_labels is None:
        best_k = 1
        best_labels = np.zeros(n_channels, dtype=int)
        best_score = np.nan

    return {
        "best_k": int(best_k),
        "labels": best_labels.astype(int),
        "silhouette_scores": scores,
        "best_silhouette": float(best_score) if np.isfinite(best_score) else np.nan,
    }


def contiguity_report(
    channel_table: pd.DataFrame,
    labels: np.ndarray,
    depth_col: str = "depth",
) -> dict:
    """
    Check whether clusters are contiguous along probe depth.

    A cluster is contiguous if its channels form one run after sorting by depth.

    Example:
        labels along depth: 0 0 1 1 2 2
        all clusters contiguous: True

        labels along depth: 0 1 0 1 2 2
        cluster 0 and 1 are not contiguous.
    """
    df = channel_table.copy()
    df["cluster"] = labels
    df = df.sort_values(depth_col).reset_index(drop=True)

    ordered_labels = df["cluster"].to_numpy()

    cluster_runs = {}
    cluster_is_contiguous = {}

    for cluster_id in sorted(df["cluster"].unique()):
        mask = ordered_labels == cluster_id

        # Count number of contiguous runs.
        runs = 0
        in_run = False
        for value in mask:
            if value and not in_run:
                runs += 1
                in_run = True
            elif not value:
                in_run = False

        cluster_runs[int(cluster_id)] = int(runs)
        cluster_is_contiguous[int(cluster_id)] = bool(runs <= 1)

    all_contiguous = all(cluster_is_contiguous.values())

    return {
        "all_clusters_contiguous": bool(all_contiguous),
        "cluster_runs": cluster_runs,
        "cluster_is_contiguous": cluster_is_contiguous,
        "ordered_channel_ids": df["channel_id"].astype(int).tolist(),
        "ordered_clusters": ordered_labels.astype(int).tolist(),
    }


def save_probe_outputs(
    out_dir: Path,
    session_id: int,
    probe_id: int,
    channel_table: pd.DataFrame,
    corr: np.ndarray,
    features: np.ndarray,
    cluster_result: dict,
    contig: dict,
    timing: dict,
    extra_summary: dict,
) -> dict:
    """
    Save NPZ, CSV, and JSON summary for one probe.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = cluster_result["labels"]

    table = channel_table.copy()
    table["cluster"] = labels

    # Sort by depth for readability.
    table = table.sort_values("depth").reset_index(drop=True)

    csv_path = out_dir / f"probe_{probe_id}_channel_clusters.csv"
    npz_path = out_dir / f"probe_{probe_id}_channel_clusters.npz"
    json_path = out_dir / f"probe_{probe_id}_summary.json"

    table.to_csv(csv_path, index=False)

    np.savez_compressed(
        npz_path,
        session_id=session_id,
        probe_id=probe_id,
        channel_ids=channel_table["channel_id"].to_numpy(),
        depth=channel_table["depth"].to_numpy(),
        labels=labels,
        corr=corr,
        features=features,
    )

    summary = {
        "session_id": int(session_id),
        "probe_id": int(probe_id),
        "n_channels": int(len(labels)),
        "best_k": int(cluster_result["best_k"]),
        "best_silhouette": cluster_result["best_silhouette"],
        "silhouette_scores": cluster_result["silhouette_scores"],
        "all_clusters_contiguous": contig["all_clusters_contiguous"],
        "cluster_runs": contig["cluster_runs"],
        "cluster_is_contiguous": contig["cluster_is_contiguous"],
        "timing_seconds": timing,
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
        **extra_summary,
    }

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ---------------------------------------------------------------------
# Main probe/session pipeline
# ---------------------------------------------------------------------

def process_probe(
    session,
    session_id: int,
    probe_id: int,
    out_dir: Path,
    args,
) -> dict:
    """
    Process one probe.
    """
    t0 = time.perf_counter()
    timing = {}

    print(f"\nSession {session_id}, probe {probe_id}: loading LFP...")
    step = time.perf_counter()
    lfp = session.get_lfp(probe_id)
    timing["load_lfp"] = time.perf_counter() - step

    print(f"Session {session_id}, probe {probe_id}: finding natural_scenes...")
    step = time.perf_counter()
    ns = find_natural_scenes_presentations(session.stimulus_presentations)
    timing["find_natural_scenes"] = time.perf_counter() - step

    print(
        f"Session {session_id}, probe {probe_id}: sampling LFP from "
        f"{len(ns)} natural_scenes presentations..."
    )
    step = time.perf_counter()
    X, lfp_channel_ids, _ = sample_lfp_from_intervals(
        lfp=lfp,
        intervals=ns,
        start_offset=args.start_offset,
        max_window_s=args.max_window_s,
        max_presentations=args.max_presentations,
        samples_per_presentation=args.samples_per_presentation,
        random_seed=args.random_seed,
    )
    timing["sample_lfp"] = time.perf_counter() - step

    print(
        f"Session {session_id}, probe {probe_id}: sampled X shape = {X.shape} "
        f"[timepoints x channels]"
    )

    print(f"Session {session_id}, probe {probe_id}: building channel depth table...")
    step = time.perf_counter()
    channel_table = get_channel_depth_table(session, probe_id, lfp_channel_ids)
    timing["channel_depth_table"] = time.perf_counter() - step

    print(f"Session {session_id}, probe {probe_id}: computing correlation features...")
    step = time.perf_counter()
    features, corr = compute_correlation_features(X)
    timing["compute_features"] = time.perf_counter() - step

    print(f"Session {session_id}, probe {probe_id}: selecting K and clustering...")
    step = time.perf_counter()
    cluster_result = choose_k_and_cluster(
        features,
        min_k=args.min_k,
        max_k=args.max_k,
        random_seed=args.random_seed,
        n_init=args.n_init,
    )
    timing["cluster"] = time.perf_counter() - step

    print(
        f"Session {session_id}, probe {probe_id}: best K = {cluster_result['best_k']}, "
        f"silhouette = {cluster_result['best_silhouette']:.4f}"
    )

    print(f"Session {session_id}, probe {probe_id}: checking cluster contiguity...")
    step = time.perf_counter()
    contig = contiguity_report(channel_table, cluster_result["labels"])
    timing["contiguity"] = time.perf_counter() - step

    print(
        f"Session {session_id}, probe {probe_id}: "
        f"all clusters contiguous = {contig['all_clusters_contiguous']}"
    )

    timing["total_probe"] = time.perf_counter() - t0

    extra_summary = {
        "n_natural_scenes_presentations_total": int(len(ns)),
        "sampled_lfp_timepoints": int(X.shape[0]),
        "samples_per_presentation": int(args.samples_per_presentation),
        "max_presentations": None if args.max_presentations is None else int(args.max_presentations),
        "start_offset": float(args.start_offset),
        "max_window_s": float(args.max_window_s),
    }

    probe_out_dir = out_dir / f"session_{session_id}"
    summary = save_probe_outputs(
        out_dir=probe_out_dir,
        session_id=session_id,
        probe_id=probe_id,
        channel_table=channel_table,
        corr=corr,
        features=features,
        cluster_result=cluster_result,
        contig=contig,
        timing=timing,
        extra_summary=extra_summary,
    )

    print(
        f"Session {session_id}, probe {probe_id}: done in "
        f"{timing['total_probe']:.2f} seconds."
    )

    return summary


def get_probe_ids_for_session(session) -> list[int]:
    """
    Return probe IDs for session.

    Allen session object usually has session.probes as a DataFrame.
    """
    probes = session.probes

    if isinstance(probes, pd.DataFrame):
        if "id" in probes.columns:
            return [int(x) for x in probes["id"].values]
        else:
            return [int(x) for x in probes.index.values]

    raise ValueError("Could not infer probe ids from session.probes")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Allen Neuropixels cache directory containing manifest.json.",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory for clustering outputs. Defaults to output-dir/channel_clustering_natural_scenes.",
    )

    parser.add_argument(
        "--session-id",
        type=int,
        default=None,
        help="Optional single session ID. If omitted, loops over sessions with natural_scenes.",
    )

    parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Optional maximum number of sessions to process.",
    )

    parser.add_argument(
        "--max-probes-per-session",
        type=int,
        default=None,
        help="Optional maximum number of probes per session.",
    )

    parser.add_argument(
        "--max-presentations",
        type=int,
        default=400,
        help=(
            "Maximum natural_scenes presentations sampled per probe. "
            "Use None-like value by passing -1 to use all."
        ),
    )

    parser.add_argument(
        "--samples-per-presentation",
        type=int,
        default=20,
        help="Number of LFP timepoints sampled from each natural-scenes presentation.",
    )

    parser.add_argument(
        "--start-offset",
        type=float,
        default=0.0,
        help="Seconds after stimulus onset to begin sampling.",
    )

    parser.add_argument(
        "--max-window-s",
        type=float,
        default=0.25,
        help=(
            "Maximum window length in seconds after start_offset. "
            "The script also clips to stop_time, so it should not overflow into next stimulus."
        ),
    )

    parser.add_argument(
        "--min-k",
        type=int,
        default=2,
        help="Minimum K for KMeans.",
    )

    parser.add_argument(
        "--max-k",
        type=int,
        default=20,
        help="Maximum K for KMeans. Actual max is clipped to n_channels - 1.",
    )

    parser.add_argument(
        "--n-init",
        type=int,
        default=20,
        help="KMeans n_init.",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed.",
    )

    args = parser.parse_args()

    if args.max_presentations == -1:
        args.max_presentations = None

    output_dir = args.output_dir
    manifest_path = os.path.join(output_dir, "manifest.json")

    save_dir = (
        Path(args.save_dir)
        if args.save_dir is not None
        else Path(output_dir) / "channel_clustering_natural_scenes"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Neuropixels LFP channel clustering during natural_scenes")
    print("=" * 100)
    print(f"Allen cache: {output_dir}")
    print(f"Manifest:    {manifest_path}")
    print(f"Save dir:    {save_dir}")
    print("=" * 100)

    global_t0 = time.perf_counter()

    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

    if args.session_id is not None:
        session_ids = [int(args.session_id)]
    else:
        print("Loading session table...")
        sessions = cache.get_session_table()

        # Defensive filtering. Some tables have stimulus acronyms/names as list-like strings.
        if "ecephys_structure_acronyms" in sessions.columns:
            pass

        if "session_type" in sessions.columns:
            # This is not always enough, but helps.
            ns_sessions = sessions[
                sessions["session_type"].astype(str).str.contains(
                    "brain_observatory", case=False, na=False
                )
            ]
        else:
            ns_sessions = sessions

        session_ids = [int(x) for x in ns_sessions.index.values]

        if args.max_sessions is not None:
            session_ids = session_ids[: args.max_sessions]

    print(f"Candidate sessions: {len(session_ids)}")

    all_summaries = []

    for i, session_id in enumerate(session_ids, start=1):
        print("\n" + "#" * 100)
        print(f"Processing session {i}/{len(session_ids)}: {session_id}")
        print("#" * 100)

        session_t0 = time.perf_counter()

        try:
            session = cache.get_session_data(session_id)

            # Skip sessions with no natural_scenes.
            try:
                _ = find_natural_scenes_presentations(session.stimulus_presentations)
            except Exception as e:
                print(f"Skipping session {session_id}: {e}")
                continue

            probe_ids = get_probe_ids_for_session(session)

            if args.max_probes_per_session is not None:
                probe_ids = probe_ids[: args.max_probes_per_session]

            print(f"Session {session_id}: found {len(probe_ids)} probes.")

            for probe_id in probe_ids:
                try:
                    summary = process_probe(
                        session=session,
                        session_id=session_id,
                        probe_id=probe_id,
                        out_dir=save_dir,
                        args=args,
                    )
                    all_summaries.append(summary)

                    summary_csv = save_dir / "all_probe_cluster_summary.csv"
                    pd.DataFrame(all_summaries).to_csv(summary_csv, index=False)

                except Exception as e:
                    print(f"ERROR processing session {session_id}, probe {probe_id}: {e}")
                    traceback.print_exc()

                    error_summary = {
                        "session_id": int(session_id),
                        "probe_id": int(probe_id),
                        "error": str(e),
                    }
                    all_summaries.append(error_summary)

                    summary_csv = save_dir / "all_probe_cluster_summary.csv"
                    pd.DataFrame(all_summaries).to_csv(summary_csv, index=False)

            print(
                f"Session {session_id}: finished in "
                f"{time.perf_counter() - session_t0:.2f} seconds."
            )

        except Exception as e:
            print(f"ERROR loading/processing session {session_id}: {e}")
            traceback.print_exc()

            error_summary = {
                "session_id": int(session_id),
                "probe_id": None,
                "error": str(e),
            }
            all_summaries.append(error_summary)

            summary_csv = save_dir / "all_probe_cluster_summary.csv"
            pd.DataFrame(all_summaries).to_csv(summary_csv, index=False)

    total_time = time.perf_counter() - global_t0

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print(f"Total runtime: {total_time:.2f} seconds")
    print(f"Saved outputs to: {save_dir}")

    summary_csv = save_dir / "all_probe_cluster_summary.csv"
    pd.DataFrame(all_summaries).to_csv(summary_csv, index=False)
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()

'''
python cluster_lfp_channels_natural_scenes.py \
  --output-dir /media/maria/notsudata/AllenNeuropixels \
  --save-dir /media/maria/notsudata/NeuropixelDataProc \
  --max-sessions 3 \
  --max-probes-per-session 1 \
  --max-presentations 400 \
  --samples-per-presentation 20 \
  --max-k 20

python cluster_lfp_channels_natural_scenes.py \
  --output-dir /media/maria/notsudata/AllenNeuropixels \
  --save-dir /home/maria/LFPExperiments/experiments/013--ChannelClustering/results \
  --max-presentations 400 \
  --samples-per-presentation 20 \
  --max-k 20

python cluster_lfp_channels_natural_scenes.py \
  --output-dir /media/maria/notsudata/AllenNeuropixels \
  --save-dir /media/maria/notsudata/NeuropixelDataProc\
  --max-probes-per-session 1 \
  --max-presentations 100 \
  --samples-per-presentation 5 \
  --max-k 12
'''