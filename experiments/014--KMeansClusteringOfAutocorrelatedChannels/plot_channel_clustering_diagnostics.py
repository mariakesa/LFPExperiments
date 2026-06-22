#!/usr/bin/env python3
"""
Diagnostic plots for Neuropixels LFP channel clustering.

Reads outputs from cluster_lfp_channels_natural_scenes.py:

    save_dir/
        all_probe_cluster_summary.csv
        session_<SESSION_ID>/
            probe_<PROBE_ID>_channel_clusters.npz
            probe_<PROBE_ID>_channel_clusters.csv
            probe_<PROBE_ID>_summary.json

Produces:
    save_dir/diagnostic_plots/
        global_best_k_hist.png
        global_silhouette_hist.png
        global_k_vs_silhouette.png
        global_contiguity_counts.png
        global_runtime_hist.png
        global_probe_quality_table.csv
        per_probe/
            session_<ID>_probe_<ID>_diagnostics.png
            session_<ID>_probe_<ID>_corr_depth_sorted.png
            session_<ID>_probe_<ID>_corr_cluster_sorted.png
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_bool(x):
    if isinstance(x, bool):
        return x
    if pd.isna(x):
        return False
    return str(x).strip().lower() in {"true", "1", "yes"}


def safe_read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def safe_literal_dict(x):
    """
    CSV may contain dict-like strings. Convert safely if possible.
    """
    if isinstance(x, dict):
        return x
    if pd.isna(x):
        return {}
    try:
        return ast.literal_eval(str(x))
    except Exception:
        return {}


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_summary(save_dir: Path) -> pd.DataFrame:
    summary_path = save_dir / "all_probe_cluster_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Could not find summary CSV: {summary_path}")

    df = pd.read_csv(summary_path)

    required = ["session_id", "probe_id", "best_k", "best_silhouette", "all_clusters_contiguous"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Summary CSV missing columns: {missing}")

    df = df.copy()
    df["all_clusters_contiguous"] = df["all_clusters_contiguous"].apply(parse_bool)
    df["best_k"] = pd.to_numeric(df["best_k"], errors="coerce")
    df["best_silhouette"] = pd.to_numeric(df["best_silhouette"], errors="coerce")

    if "n_channels" in df.columns:
        df["n_channels"] = pd.to_numeric(df["n_channels"], errors="coerce")

    if "sampled_lfp_timepoints" in df.columns:
        df["sampled_lfp_timepoints"] = pd.to_numeric(df["sampled_lfp_timepoints"], errors="coerce")

    return df


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Heuristic probe quality labels.

    Important:
        These are not scientific truth.
        They are triage labels for deciding what to inspect next.
    """
    out = df.copy()

    out["rich_k"] = out["best_k"] >= 4
    out["very_low_k"] = out["best_k"] <= 2
    out["good_silhouette"] = out["best_silhouette"] >= 0.65
    out["high_silhouette"] = out["best_silhouette"] >= 0.70

    # K=2 + non-contiguous is suspicious for a depth-zone interpretation.
    # It may be noisy, common-mode dominated, polarity split, or a real nonlocal functional split.
    out["suspicious_mixed_two_cluster"] = (
        (out["best_k"] <= 2)
        & (~out["all_clusters_contiguous"])
    )

    # Nice first-pass candidates for meaningful spatial LFP zones.
    out["good_spatial_candidate"] = (
        (out["best_k"] >= 4)
        & (out["best_silhouette"] >= 0.60)
        & (out["all_clusters_contiguous"])
    )

    # Interesting but anatomically messy.
    out["functional_not_spatial_candidate"] = (
        (out["best_k"] >= 4)
        & (out["best_silhouette"] >= 0.60)
        & (~out["all_clusters_contiguous"])
    )

    return out


def plot_global_diagnostics(df: pd.DataFrame, out_dir: Path):
    ensure_dir(out_dir)

    # 1. best K histogram
    plt.figure(figsize=(8, 5))
    values = df["best_k"].dropna().astype(int)
    bins = np.arange(values.min() - 0.5, values.max() + 1.5, 1)
    plt.hist(values, bins=bins)
    plt.xlabel("Automatically selected K")
    plt.ylabel("Number of probes")
    plt.title("Distribution of selected channel-cluster counts")
    plt.xticks(sorted(values.unique()))
    plt.tight_layout()
    plt.savefig(out_dir / "global_best_k_hist.png", dpi=200)
    plt.close()

    # 2. silhouette histogram
    plt.figure(figsize=(8, 5))
    plt.hist(df["best_silhouette"].dropna(), bins=12)
    plt.xlabel("Best silhouette score")
    plt.ylabel("Number of probes")
    plt.title("Distribution of best silhouette scores")
    plt.tight_layout()
    plt.savefig(out_dir / "global_silhouette_hist.png", dpi=200)
    plt.close()

    # 3. K vs silhouette, contiguity encoded by marker
    plt.figure(figsize=(8, 5))

    contiguous = df["all_clusters_contiguous"]
    plt.scatter(
        df.loc[~contiguous, "best_k"],
        df.loc[~contiguous, "best_silhouette"],
        marker="x",
        s=70,
        label="not contiguous",
    )
    plt.scatter(
        df.loc[contiguous, "best_k"],
        df.loc[contiguous, "best_silhouette"],
        marker="o",
        s=70,
        label="contiguous",
    )

    plt.xlabel("Best K")
    plt.ylabel("Best silhouette")
    plt.title("Cluster richness vs cluster separation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "global_k_vs_silhouette.png", dpi=200)
    plt.close()

    # 4. contiguity counts
    plt.figure(figsize=(6, 5))
    counts = df["all_clusters_contiguous"].value_counts().sort_index()
    labels = ["not contiguous" if idx is False else "contiguous" for idx in counts.index]
    plt.bar(labels, counts.values)
    plt.ylabel("Number of probes")
    plt.title("Are K-Means clusters contiguous along probe depth?")
    plt.tight_layout()
    plt.savefig(out_dir / "global_contiguity_counts.png", dpi=200)
    plt.close()

    # 5. runtime histogram if available
    if "timing_seconds" in df.columns:
        # timing_seconds may be a dict string. Easier to use total_probe from JSON later.
        pass

    if "sampled_lfp_timepoints" in df.columns:
        plt.figure(figsize=(7, 5))
        plt.hist(df["sampled_lfp_timepoints"].dropna(), bins=10)
        plt.xlabel("Sampled LFP timepoints")
        plt.ylabel("Number of probes")
        plt.title("Sampled LFP data size per probe")
        plt.tight_layout()
        plt.savefig(out_dir / "global_sampled_timepoints_hist.png", dpi=200)
        plt.close()

    # 6. quality category counts
    quality_cols = [
        "good_spatial_candidate",
        "functional_not_spatial_candidate",
        "suspicious_mixed_two_cluster",
    ]
    existing_quality_cols = [c for c in quality_cols if c in df.columns]
    if existing_quality_cols:
        counts = {c: int(df[c].sum()) for c in existing_quality_cols}

        plt.figure(figsize=(9, 5))
        plt.bar(list(counts.keys()), list(counts.values()))
        plt.ylabel("Number of probes")
        plt.title("Heuristic probe categories")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "global_probe_quality_categories.png", dpi=200)
        plt.close()


def reorder_by_depth(depth: np.ndarray):
    return np.argsort(depth)


def reorder_by_cluster_then_depth(labels: np.ndarray, depth: np.ndarray):
    return np.lexsort((depth, labels))


def compute_cluster_boundaries(labels_sorted: np.ndarray):
    """
    Return boundary locations between adjacent cluster blocks.
    """
    boundaries = []
    for i in range(1, len(labels_sorted)):
        if labels_sorted[i] != labels_sorted[i - 1]:
            boundaries.append(i - 0.5)
    return boundaries


def plot_matrix_with_boundaries(matrix, labels_sorted, title, out_path):
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")

    boundaries = compute_cluster_boundaries(labels_sorted)
    for b in boundaries:
        plt.axhline(b)
        plt.axvline(b)

    plt.xlabel("Channel index after sorting")
    plt.ylabel("Channel index after sorting")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_per_probe(save_dir: Path, row: pd.Series, out_dir: Path):
    session_id = int(row["session_id"])
    probe_id = int(row["probe_id"])

    session_dir = save_dir / f"session_{session_id}"
    npz_path = session_dir / f"probe_{probe_id}_channel_clusters.npz"
    json_path = session_dir / f"probe_{probe_id}_summary.json"

    if not npz_path.exists():
        print(f"Missing NPZ, skipping: {npz_path}")
        return

    data = np.load(npz_path, allow_pickle=True)

    corr = data["corr"]
    labels = data["labels"].astype(int)
    channel_ids = data["channel_ids"]
    depth = data["depth"].astype(float)

    summary = safe_read_json(json_path)
    silhouette_scores = summary.get("silhouette_scores", {})
    cluster_runs = summary.get("cluster_runs", {})
    all_contiguous = summary.get("all_clusters_contiguous", row["all_clusters_contiguous"])

    best_k = int(row["best_k"])
    best_sil = float(row["best_silhouette"])

    ensure_dir(out_dir)

    # Depth-sorted correlation matrix
    idx_depth = reorder_by_depth(depth)
    corr_depth = corr[np.ix_(idx_depth, idx_depth)]
    labels_depth = labels[idx_depth]

    plot_matrix_with_boundaries(
        corr_depth,
        labels_depth,
        title=f"Depth-sorted correlation\nsession {session_id}, probe {probe_id}, K={best_k}, sil={best_sil:.3f}",
        out_path=out_dir / f"session_{session_id}_probe_{probe_id}_corr_depth_sorted.png",
    )

    # Cluster-then-depth sorted correlation matrix
    idx_cluster = reorder_by_cluster_then_depth(labels, depth)
    corr_cluster = corr[np.ix_(idx_cluster, idx_cluster)]
    labels_cluster = labels[idx_cluster]

    plot_matrix_with_boundaries(
        corr_cluster,
        labels_cluster,
        title=f"Cluster-sorted correlation\nsession {session_id}, probe {probe_id}, contiguous={all_contiguous}",
        out_path=out_dir / f"session_{session_id}_probe_{probe_id}_corr_cluster_sorted.png",
    )

    # Multi-panel per-probe diagnostic
    fig = plt.figure(figsize=(13, 9))

    # Panel 1: cluster labels along depth
    ax1 = fig.add_subplot(2, 3, 1)
    order = np.argsort(depth)
    y = np.arange(len(labels))
    ax1.scatter(labels[order], y, s=25)
    ax1.set_xlabel("Cluster label")
    ax1.set_ylabel("Channel rank by depth")
    ax1.set_title("Cluster labels along depth")
    ax1.invert_yaxis()

    # Panel 2: adjacent-channel correlations
    ax2 = fig.add_subplot(2, 3, 2)
    corr_depth_full = corr[np.ix_(order, order)]
    adj = np.diag(corr_depth_full, k=1)
    ax2.plot(adj)
    ax2.set_ylim(-1, 1)
    ax2.set_xlabel("Adjacent channel pair along depth")
    ax2.set_ylabel("Correlation")
    ax2.set_title("Adjacent-channel correlation")

    # Panel 3: cluster sizes
    ax3 = fig.add_subplot(2, 3, 3)
    unique, counts = np.unique(labels, return_counts=True)
    ax3.bar(unique.astype(str), counts)
    ax3.set_xlabel("Cluster")
    ax3.set_ylabel("Number of channels")
    ax3.set_title("Cluster sizes")

    # Panel 4: silhouette curve
    ax4 = fig.add_subplot(2, 3, 4)
    if silhouette_scores:
        ks = []
        vals = []
        for k, v in silhouette_scores.items():
            try:
                ks.append(int(k))
                vals.append(float(v))
            except Exception:
                pass

        if ks:
            order_k = np.argsort(ks)
            ks = np.asarray(ks)[order_k]
            vals = np.asarray(vals)[order_k]
            ax4.plot(ks, vals, marker="o")
            ax4.axvline(best_k, linestyle="--")
            ax4.set_xlabel("K")
            ax4.set_ylabel("Silhouette")
            ax4.set_title("K selection curve")
    else:
        ax4.text(0.1, 0.5, "No silhouette_scores found")
        ax4.set_title("K selection curve")

    # Panel 5: mean correlation within vs between clusters
    ax5 = fig.add_subplot(2, 3, 5)
    within_vals = []
    between_vals = []

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if labels[i] == labels[j]:
                within_vals.append(corr[i, j])
            else:
                between_vals.append(corr[i, j])

    ax5.boxplot([within_vals, between_vals], labels=["within", "between"])
    ax5.set_ylim(-1, 1)
    ax5.set_ylabel("Correlation")
    ax5.set_title("Within/between cluster correlations")

    # Panel 6: metadata text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")

    cluster_runs_text = str(cluster_runs)
    if len(cluster_runs_text) > 300:
        cluster_runs_text = cluster_runs_text[:300] + "..."

    text = (
        f"session_id: {session_id}\n"
        f"probe_id: {probe_id}\n"
        f"n_channels: {len(labels)}\n"
        f"best_k: {best_k}\n"
        f"best_silhouette: {best_sil:.4f}\n"
        f"all_contiguous: {all_contiguous}\n"
        f"cluster_runs:\n{cluster_runs_text}\n"
    )
    ax6.text(0.0, 1.0, text, va="top", family="monospace")
    ax6.set_title("Summary")

    fig.suptitle(f"Channel clustering diagnostics: session {session_id}, probe {probe_id}", y=1.02)
    fig.tight_layout()

    out_path = out_dir / f"session_{session_id}_probe_{probe_id}_diagnostics.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_probe_montage(df: pd.DataFrame, save_dir: Path, out_dir: Path, max_probes: int | None = None):
    """
    Make a compact image where each row is one probe and columns are depth-sorted channels.
    Pixel value is the cluster label.

    Because cluster labels are arbitrary per probe, this is mostly a visual contiguity diagnostic,
    not a cross-probe label comparison.
    """
    rows = []

    selected = df.copy()
    selected = selected.sort_values(["best_k", "best_silhouette"], ascending=[False, False])

    if max_probes is not None:
        selected = selected.head(max_probes)

    names = []
    max_channels = 0

    for _, row in selected.iterrows():
        session_id = int(row["session_id"])
        probe_id = int(row["probe_id"])

        npz_path = (
            save_dir
            / f"session_{session_id}"
            / f"probe_{probe_id}_channel_clusters.npz"
        )

        if not npz_path.exists():
            continue

        data = np.load(npz_path, allow_pickle=True)
        labels = data["labels"].astype(float)
        depth = data["depth"].astype(float)

        order = np.argsort(depth)
        labels_depth = labels[order]

        rows.append(labels_depth)
        names.append(f"{session_id}/{probe_id}")
        max_channels = max(max_channels, len(labels_depth))

    if not rows:
        return

    M = np.full((len(rows), max_channels), np.nan)
    for i, labels_depth in enumerate(rows):
        M[i, : len(labels_depth)] = labels_depth

    plt.figure(figsize=(14, max(5, 0.28 * len(rows))))
    plt.imshow(M, aspect="auto", interpolation="nearest")
    plt.colorbar(label="Cluster label, arbitrary per probe")
    plt.xlabel("Channel rank by depth")
    plt.ylabel("Probe")
    plt.yticks(np.arange(len(names)), names, fontsize=7)
    plt.title("Depth-sorted cluster labels across probes")
    plt.tight_layout()
    plt.savefig(out_dir / "global_probe_depth_cluster_montage.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save-dir",
        type=str,
        default="/media/maria/notsudata/NeuropixelDataProc",
        help="Directory containing clustering outputs.",
    )

    parser.add_argument(
        "--max-per-probe-plots",
        type=int,
        default=None,
        help="Maximum number of probes to make detailed per-probe plots for. Default: all.",
    )

    parser.add_argument(
        "--only-good-candidates",
        action="store_true",
        help="Only make per-probe plots for good_spatial_candidate probes.",
    )

    parser.add_argument(
        "--only-suspicious",
        action="store_true",
        help="Only make per-probe plots for suspicious mixed K<=2 probes.",
    )

    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    plot_dir = save_dir / "diagnostic_plots"
    per_probe_dir = plot_dir / "per_probe"

    ensure_dir(plot_dir)
    ensure_dir(per_probe_dir)

    df = load_summary(save_dir)
    df = add_quality_flags(df)

    quality_csv = plot_dir / "global_probe_quality_table.csv"
    df.to_csv(quality_csv, index=False)

    print("=" * 100)
    print("Loaded clustering summary")
    print("=" * 100)
    print(f"n probes: {len(df)}")
    print(f"best K counts:\n{df['best_k'].value_counts().sort_index()}")
    print(f"\ncontiguity counts:\n{df['all_clusters_contiguous'].value_counts()}")
    print(f"\nSaved quality table to: {quality_csv}")

    plot_global_diagnostics(df, plot_dir)

    make_probe_montage(df, save_dir, plot_dir)

    selected = df.copy()

    if args.only_good_candidates:
        selected = selected[selected["good_spatial_candidate"]].copy()

    if args.only_suspicious:
        selected = selected[selected["suspicious_mixed_two_cluster"]].copy()

    # Default ordering:
    # show rich and high-silhouette probes first, then suspicious probes.
    selected = selected.sort_values(
        ["good_spatial_candidate", "best_k", "best_silhouette"],
        ascending=[False, False, False],
    )

    if args.max_per_probe_plots is not None:
        selected = selected.head(args.max_per_probe_plots)

    print(f"\nMaking per-probe plots for {len(selected)} probes...")

    for _, row in selected.iterrows():
        session_id = int(row["session_id"])
        probe_id = int(row["probe_id"])
        print(f"  plotting session {session_id}, probe {probe_id}")
        plot_per_probe(save_dir, row, per_probe_dir)

    print("\nDONE")
    print(f"Plots saved to: {plot_dir}")


if __name__ == "__main__":
    main()

'''
python plot_channel_clustering_diagnostics.py \
  --save-dir /media/maria/notsudata/NeuropixelDataProc
'''