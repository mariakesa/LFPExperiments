#!/usr/bin/env python3
"""
Session-level summary of simultaneous dorsal/ventral stream-candidate recordings
in Allen Visual Coding Neuropixels.

Question
--------
How many Allen Neuropixels sessions/experiments contain simultaneous recordings
from both:

    dorsal-stream-candidate visual cortex:
        VISal, VISrl, VISam, VISpm

and

    ventral-stream-candidate visual cortex:
        VISl, VISli, VISpor

Important distinction
---------------------
This is SESSION-level, not single-probe-level.

A single probe may usually pass through one cortical target plus deeper structures.
But a session can contain multiple simultaneously inserted probes, so a session can
contain dorsal and ventral visual recordings even if no individual probe contains both.

Outputs
-------
1. channels_with_stream_groups.csv
2. probes_with_session_stream_groups.csv
3. session_dorsal_ventral_summary.csv
4. session_category_counts.csv
5. session_category_counts.png
6. session_probe_counts_dorsal_vs_ventral.png
7. session_dorsal_ventral_presence_matrix.png

Example
-------
python summarize_sessions_dorsal_ventral.py \
  --manifest /media/maria/notsudata/AllenNeuropixels/manifest.json \
  --output-dir /home/maria/Science/allen_np_session_dorsal_ventral_summary \
  --min-channels-per-probe-group 2 \
  --make-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)


# =============================================================================
# Anatomical stream-candidate labels
# =============================================================================

STREAM_GROUPS = {
    # Wang dorsal module: AL, RL, AM, PM, A.
    # Allen visual coding commonly has VISal, VISrl, VISam, VISpm.
    "dorsal_stream_candidate_visual": {
        "VISal", "VISrl", "VISam", "VISpm",
    },

    # Wang ventral module: LM, LI, POR, P plus V1.
    # In Allen Visual Coding Neuropixels, the clean common ventral-ish cortical
    # label is usually VISl; VISli/VISpor may appear in some metadata.
    "ventral_stream_candidate_visual": {
        "VISl", "VISli", "VISpor",
    },

    # Treat VISp as shared primary input, not clean ventral.
    "shared_primary_visual": {
        "VISp", "VIS",
    },

    # Downstream/context structures. Useful but not counted as ventral visual cortex.
    "parahippocampal_hippocampal_context": {
        "CA1", "CA2", "CA3", "DG", "SUB", "POST", "PRE", "ProS", "HPF",
        "PP",
    },

    "visual_thalamus": {
        "LGd", "LGv", "LP", "LD", "POL",
    },

    "orienting_action_subcortical": {
        "SCop", "SCsg", "SCzo", "SCig", "SCiw",
        "NOT", "APN", "MB", "MRN", "CP",
    },
}


def classify_acronym(acronym: object) -> str:
    if acronym is None or pd.isna(acronym):
        return "unknown"

    ac = str(acronym)
    if ac.lower() in {"nan", "none", ""}:
        return "unknown"

    for group_name, acronyms in STREAM_GROUPS.items():
        if ac in acronyms:
            return group_name

    return "other"


# =============================================================================
# Robust dataframe helpers
# =============================================================================

def first_existing(columns: Iterable[str], candidates: list[str]) -> Optional[str]:
    columns = set(columns)
    for c in candidates:
        if c in columns:
            return c
    return None


def require_column(df: pd.DataFrame, candidates: list[str], table_name: str) -> str:
    col = first_existing(df.columns, candidates)
    if col is None:
        raise ValueError(
            f"Could not find expected column in {table_name}.\n"
            f"Tried: {candidates}\n"
            f"Available columns:\n{list(df.columns)}"
        )
    return col


def normalize_index_name(df: pd.DataFrame, target_name: str) -> pd.DataFrame:
    """
    AllenSDK often stores IDs in the index. This makes the ID a stable column.
    """
    out = df.copy()

    if target_name in out.columns:
        return out

    old_index_name = out.index.name
    out = out.reset_index()

    if target_name in out.columns:
        return out

    candidates = []
    if old_index_name is not None:
        candidates.append(old_index_name)

    candidates += [
        "index",
        "id",
        "ecephys_session_id",
        "session_id",
        "ecephys_probe_id",
        "probe_id",
        "ecephys_channel_id",
        "channel_id",
    ]

    for c in candidates:
        if c in out.columns and target_name not in out.columns:
            out = out.rename(columns={c: target_name})
            break

    return out


def safe_bool(x) -> bool:
    if isinstance(x, bool):
        return x
    if pd.isna(x):
        return False
    return str(x).lower() in {"true", "1", "yes", "y"}


# =============================================================================
# Core analysis
# =============================================================================

def load_and_classify_channels(manifest: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache = EcephysProjectCache.from_warehouse(manifest=manifest)

    print("Loading AllenSDK metadata tables...")
    sessions = cache.get_session_table()
    probes = cache.get_probes()
    channels = cache.get_channels()

    sessions = normalize_index_name(sessions, "ecephys_session_id")
    probes = normalize_index_name(probes, "ecephys_probe_id")
    channels = normalize_index_name(channels, "ecephys_channel_id")

    # Standardize important columns.
    probe_id_col_channels = require_column(
        channels,
        ["ecephys_probe_id", "probe_id"],
        "channels",
    )

    probe_id_col_probes = require_column(
        probes,
        ["ecephys_probe_id", "probe_id"],
        "probes",
    )

    session_id_col_probes = require_column(
        probes,
        ["ecephys_session_id", "session_id"],
        "probes",
    )

    acronym_col = require_column(
        channels,
        ["ecephys_structure_acronym", "structure_acronym"],
        "channels",
    )

    # Merge session ID from probe table onto channels.
    probe_meta_keep = [probe_id_col_probes, session_id_col_probes]
    for c in ["name", "description", "sampling_rate", "lfp_sampling_rate"]:
        if c in probes.columns:
            probe_meta_keep.append(c)

    probe_meta = probes[probe_meta_keep].copy()
    probe_meta = probe_meta.rename(
        columns={
            probe_id_col_probes: "ecephys_probe_id",
            session_id_col_probes: "ecephys_session_id",
        }
    )

    channels = channels.merge(
        probe_meta,
        left_on=probe_id_col_channels,
        right_on="ecephys_probe_id",
        how="left",
        suffixes=("", "_probe"),
    )

    channels["structure_acronym_clean"] = channels[acronym_col].astype(str)
    channels.loc[
        channels["structure_acronym_clean"].str.lower().isin(["nan", "none", ""]),
        "structure_acronym_clean",
    ] = np.nan

    channels["stream_group"] = channels["structure_acronym_clean"].apply(classify_acronym)

    return sessions, probes, channels


def summarize_probe_streams(
    channels: pd.DataFrame,
    min_channels_per_group: int,
) -> pd.DataFrame:
    """
    Probe-level summary, used as the stepping stone to session-level summary.
    A probe is marked as containing a group if it has >= min_channels_per_group
    channels in that group.
    """
    group_cols = ["ecephys_session_id", "ecephys_probe_id"]

    rows = []

    for (session_id, probe_id), df in channels.groupby(group_cols, dropna=False):
        row = {
            "ecephys_session_id": session_id,
            "ecephys_probe_id": probe_id,
            "n_channels_total": len(df),
            "n_structures": df["structure_acronym_clean"].nunique(dropna=True),
            "structures": ",".join(sorted(df["structure_acronym_clean"].dropna().unique())),
        }

        counts = df["stream_group"].value_counts(dropna=False).to_dict()

        for group in sorted(set(STREAM_GROUPS.keys()) | {"other", "unknown"}):
            row[f"n_channels__{group}"] = int(counts.get(group, 0))

        for group in STREAM_GROUPS.keys():
            row[f"has__{group}"] = (
                row[f"n_channels__{group}"] >= min_channels_per_group
            )

        row["probe_category"] = assign_probe_category(row)

        rows.append(row)

    return pd.DataFrame(rows)


def assign_probe_category(row: pd.Series) -> str:
    d = safe_bool(row.get("has__dorsal_stream_candidate_visual", False))
    v = safe_bool(row.get("has__ventral_stream_candidate_visual", False))
    p = safe_bool(row.get("has__shared_primary_visual", False))
    h = safe_bool(row.get("has__parahippocampal_hippocampal_context", False))
    t = safe_bool(row.get("has__visual_thalamus", False))
    o = safe_bool(row.get("has__orienting_action_subcortical", False))

    if d and v:
        return "dorsal + ventral visual"
    if d and h:
        return "dorsal visual + hippocampal/context"
    if v and h:
        return "ventral visual + hippocampal/context"
    if p and h:
        return "VISp/shared + hippocampal/context"
    if d:
        return "dorsal visual only"
    if v:
        return "ventral visual only"
    if p:
        return "VISp/shared only"
    if h:
        return "hippocampal/context only"
    if t:
        return "visual thalamus only"
    if o:
        return "orienting/action only"
    return "other / unknown"


def summarize_sessions(
    sessions: pd.DataFrame,
    probes_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Session-level summary.

    Important: this detects simultaneous dorsal+ventral recording at the SESSION
    level, even if the dorsal and ventral structures are on different probes.
    """
    rows = []

    for session_id, df in probes_summary.groupby("ecephys_session_id", dropna=False):
        row = {
            "ecephys_session_id": session_id,
            "n_probes_total": df["ecephys_probe_id"].nunique(),
            "n_channels_total": int(df["n_channels_total"].sum()),
            "all_structures": ",".join(
                sorted(
                    set(
                        ",".join(df["structures"].fillna("").astype(str).tolist())
                        .replace(",,", ",")
                        .strip(",")
                        .split(",")
                    )
                    - {""}
                )
            ),
        }

        # Counts of probes containing each group.
        group_names = list(STREAM_GROUPS.keys())
        for group in group_names:
            has_col = f"has__{group}"
            row[f"n_probes_with__{group}"] = int(df[has_col].sum())
            row[f"has__{group}"] = bool(df[has_col].any())

        row["has_dorsal_and_ventral_visual"] = (
            row["has__dorsal_stream_candidate_visual"]
            and row["has__ventral_stream_candidate_visual"]
        )

        row["has_dorsal_visual_and_para_context"] = (
            row["has__dorsal_stream_candidate_visual"]
            and row["has__parahippocampal_hippocampal_context"]
        )

        row["has_ventral_visual_and_para_context"] = (
            row["has__ventral_stream_candidate_visual"]
            and row["has__parahippocampal_hippocampal_context"]
        )

        row["has_any_visual_and_para_context"] = (
            (
                row["has__dorsal_stream_candidate_visual"]
                or row["has__ventral_stream_candidate_visual"]
                or row["has__shared_primary_visual"]
            )
            and row["has__parahippocampal_hippocampal_context"]
        )

        row["session_category"] = assign_session_category(row)

        rows.append(row)

    out = pd.DataFrame(rows)

    # Add optional session metadata if present.
    sessions_meta = sessions.copy()
    if "ecephys_session_id" in sessions_meta.columns:
        keep_cols = ["ecephys_session_id"]
        for c in [
            "session_type",
            "full_genotype",
            "genotype",
            "sex",
            "age_in_days",
            "experience_level",
            "image_set",
            "date_of_acquisition",
            "unit_count",
            "channel_count",
        ]:
            if c in sessions_meta.columns:
                keep_cols.append(c)

        out = out.merge(
            sessions_meta[keep_cols].drop_duplicates("ecephys_session_id"),
            on="ecephys_session_id",
            how="left",
        )

    # Useful sorting: most interesting sessions first.
    out = out.sort_values(
        [
            "has_dorsal_and_ventral_visual",
            "n_probes_with__dorsal_stream_candidate_visual",
            "n_probes_with__ventral_stream_candidate_visual",
            "n_probes_total",
        ],
        ascending=[False, False, False, False],
    )

    return out


def assign_session_category(row: pd.Series) -> str:
    d = safe_bool(row.get("has__dorsal_stream_candidate_visual", False))
    v = safe_bool(row.get("has__ventral_stream_candidate_visual", False))
    p = safe_bool(row.get("has__shared_primary_visual", False))
    h = safe_bool(row.get("has__parahippocampal_hippocampal_context", False))
    t = safe_bool(row.get("has__visual_thalamus", False))
    o = safe_bool(row.get("has__orienting_action_subcortical", False))

    if d and v and h:
        return "dorsal + ventral + hippocampal/context"
    if d and v:
        return "dorsal + ventral visual"
    if d and h:
        return "dorsal visual + hippocampal/context"
    if v and h:
        return "ventral visual + hippocampal/context"
    if p and h:
        return "VISp/shared + hippocampal/context"
    if d:
        return "dorsal visual only"
    if v:
        return "ventral visual only"
    if p:
        return "VISp/shared only"
    if h:
        return "hippocampal/context only"
    if t:
        return "visual thalamus only"
    if o:
        return "orienting/action only"
    return "other / unknown"


# =============================================================================
# Plots
# =============================================================================

def make_plots(session_summary: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Plot 1: category counts
    # -------------------------------------------------------------------------
    category_order = [
        "dorsal + ventral + hippocampal/context",
        "dorsal + ventral visual",
        "dorsal visual + hippocampal/context",
        "ventral visual + hippocampal/context",
        "VISp/shared + hippocampal/context",
        "dorsal visual only",
        "ventral visual only",
        "VISp/shared only",
        "hippocampal/context only",
        "visual thalamus only",
        "orienting/action only",
        "other / unknown",
    ]

    category_counts = (
        session_summary["session_category"]
        .value_counts()
        .reindex(category_order, fill_value=0)
        .reset_index()
    )
    category_counts.columns = ["session_category", "n_sessions"]
    category_counts = category_counts[category_counts["n_sessions"] > 0].copy()

    category_counts.to_csv(output_dir / "session_category_counts.csv", index=False)

    plot_df = category_counts.sort_values("n_sessions", ascending=True)

    plt.figure(figsize=(12, 6))
    plt.barh(plot_df["session_category"], plot_df["n_sessions"])
    plt.xlabel("Number of sessions / experiments")
    plt.ylabel("Session category")
    plt.title("Session-level anatomical stream coverage in Allen Neuropixels")

    for y, x in enumerate(plot_df["n_sessions"].values):
        plt.text(x + 0.1, y, str(int(x)), va="center")

    plt.tight_layout()
    plt.savefig(output_dir / "session_category_counts.png", dpi=180)
    plt.close()

    # -------------------------------------------------------------------------
    # Plot 2: direct dorsal vs ventral probe counts per session
    # -------------------------------------------------------------------------
    x = session_summary["n_probes_with__dorsal_stream_candidate_visual"].astype(int)
    y = session_summary["n_probes_with__ventral_stream_candidate_visual"].astype(int)

    plt.figure(figsize=(7, 6))
    plt.scatter(x, y, s=50)

    plt.xlabel("Dorsal-candidate visual probes per session")
    plt.ylabel("Ventral-candidate visual probes per session")
    plt.title("Per-session dorsal vs ventral visual probe coverage")

    max_val = int(max(x.max(), y.max(), 1))
    plt.xticks(range(max_val + 1))
    plt.yticks(range(max_val + 1))
    plt.grid(True, alpha=0.3)

    n_both = int(session_summary["has_dorsal_and_ventral_visual"].sum())
    n_total = len(session_summary)
    plt.text(
        0.02,
        0.98,
        f"Dorsal + ventral sessions: {n_both}/{n_total}",
        transform=plt.gca().transAxes,
        va="top",
    )

    plt.tight_layout()
    plt.savefig(output_dir / "session_probe_counts_dorsal_vs_ventral.png", dpi=180)
    plt.close()

    # -------------------------------------------------------------------------
    # Plot 3: presence matrix sorted by category
    # -------------------------------------------------------------------------
    matrix_cols = [
        ("has__dorsal_stream_candidate_visual", "Dorsal"),
        ("has__ventral_stream_candidate_visual", "Ventral"),
        ("has__shared_primary_visual", "VISp/shared"),
        ("has__parahippocampal_hippocampal_context", "Hipp/context"),
        ("has__visual_thalamus", "Thalamus"),
        ("has__orienting_action_subcortical", "Orient/action"),
    ]

    sorted_sessions = session_summary.copy()
    sorted_sessions["_sort_dv"] = sorted_sessions["has_dorsal_and_ventral_visual"].astype(int)
    sorted_sessions["_sort_d"] = sorted_sessions["has__dorsal_stream_candidate_visual"].astype(int)
    sorted_sessions["_sort_v"] = sorted_sessions["has__ventral_stream_candidate_visual"].astype(int)
    sorted_sessions["_sort_h"] = sorted_sessions["has__parahippocampal_hippocampal_context"].astype(int)

    sorted_sessions = sorted_sessions.sort_values(
        ["_sort_dv", "_sort_d", "_sort_v", "_sort_h", "ecephys_session_id"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)

    mat = np.vstack([
        sorted_sessions[col].astype(bool).astype(int).values
        for col, _ in matrix_cols
    ]).T

    plt.figure(figsize=(9, max(5, 0.12 * len(sorted_sessions))))
    plt.imshow(mat, aspect="auto", interpolation="nearest")
    plt.xticks(range(len(matrix_cols)), [label for _, label in matrix_cols], rotation=45, ha="right")
    plt.yticks([])

    plt.xlabel("Anatomical group present in session")
    plt.ylabel("Sessions sorted by dorsal+ventral coverage")
    plt.title("Session-level stream/group presence matrix")

    plt.tight_layout()
    plt.savefig(output_dir / "session_dorsal_ventral_presence_matrix.png", dpi=180)
    plt.close()


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to Allen Visual Coding Neuropixels manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for output CSVs and plots",
    )
    parser.add_argument(
        "--min-channels-per-probe-group",
        type=int,
        default=2,
        help=(
            "Minimum number of channels in a stream group for a probe to count "
            "as containing that group."
        ),
    )
    parser.add_argument(
        "--make-plots",
        action="store_true",
        help="Save summary plots.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Session-level dorsal/ventral stream-candidate summary")
    print("=" * 100)

    sessions, probes, channels = load_and_classify_channels(args.manifest)

    print(f"Sessions table rows: {len(sessions):,}")
    print(f"Probes table rows:   {len(probes):,}")
    print(f"Channels table rows: {len(channels):,}")

    channels_path = output_dir / "channels_with_stream_groups.csv"
    channels.to_csv(channels_path, index=False)

    print("\nChannel stream group counts:")
    print(channels["stream_group"].value_counts(dropna=False).to_string())

    probes_summary = summarize_probe_streams(
        channels=channels,
        min_channels_per_group=args.min_channels_per_probe_group,
    )

    probes_path = output_dir / "probes_with_session_stream_groups.csv"
    probes_summary.to_csv(probes_path, index=False)

    session_summary = summarize_sessions(
        sessions=sessions,
        probes_summary=probes_summary,
    )

    session_path = output_dir / "session_dorsal_ventral_summary.csv"
    session_summary.to_csv(session_path, index=False)

    n_sessions = len(session_summary)
    n_dv = int(session_summary["has_dorsal_and_ventral_visual"].sum())
    n_dvh = int(
        (
            session_summary["has_dorsal_and_ventral_visual"]
            & session_summary["has__parahippocampal_hippocampal_context"]
        ).sum()
    )

    print("\n" + "=" * 100)
    print("Main result")
    print("=" * 100)
    print(f"Total sessions / experiments: {n_sessions}")
    print(f"Sessions with dorsal + ventral visual recordings: {n_dv} / {n_sessions} ({100*n_dv/max(n_sessions,1):.1f}%)")
    print(f"Sessions with dorsal + ventral + hippocampal/context recordings: {n_dvh} / {n_sessions} ({100*n_dvh/max(n_sessions,1):.1f}%)")

    print("\nSession category counts:")
    print(session_summary["session_category"].value_counts().to_string())

    print("\nTop dorsal+ventral sessions:")
    display_cols = [
        "ecephys_session_id",
        "n_probes_total",
        "n_probes_with__dorsal_stream_candidate_visual",
        "n_probes_with__ventral_stream_candidate_visual",
        "n_probes_with__shared_primary_visual",
        "n_probes_with__parahippocampal_hippocampal_context",
        "has_dorsal_and_ventral_visual",
        "session_category",
        "all_structures",
    ]

    display_cols = [c for c in display_cols if c in session_summary.columns]

    top = session_summary[
        session_summary["has_dorsal_and_ventral_visual"]
    ][display_cols].head(30)

    if top.empty:
        print("[INFO] No sessions with both dorsal and ventral visual groups under current threshold.")
    else:
        print(top.to_string(index=False))

    if args.make_plots:
        print("\nMaking plots...")
        make_plots(session_summary, output_dir)

    print("\nSaved:")
    print(f"  {channels_path}")
    print(f"  {probes_path}")
    print(f"  {session_path}")

    if args.make_plots:
        print(f"  {output_dir / 'session_category_counts.csv'}")
        print(f"  {output_dir / 'session_category_counts.png'}")
        print(f"  {output_dir / 'session_probe_counts_dorsal_vs_ventral.png'}")
        print(f"  {output_dir / 'session_dorsal_ventral_presence_matrix.png'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
'''
python summarize_sessions_dorsal_ventral.py \
  --manifest /media/maria/notsudata/AllenNeuropixels/manifest.json \
  --output-dir /home/maria/LFPExperiments/results/allen_np_session_dorsal_ventral_summary \
  --min-channels-per-probe-group 2 \
  --make-plots'''