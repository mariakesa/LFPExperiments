#!/usr/bin/env python3
"""
Classify Allen Neuropixels probes/channels/units into dorsal/ventral/context
stream-candidate recording groups.

Goal
----
Find Neuropixels probes that span multiple anatomically meaningful systems:

    dorsal_stream_candidate_visual
    ventral_stream_candidate_visual
    parahippocampal_context
    visual_thalamus
    orienting_action_subcortical
    shared_or_primary_visual
    other

This does NOT prove that individual units belong to anatomical projection-defined
streams. It labels recording sites by Allen CCF structure acronyms using a
Wang et al. 2012-inspired anatomical prior.

Recommended use
---------------
python classify_dorsal_ventral_neuropixels_probes.py \
    --manifest /media/maria/notsudata/AllenNeuropixels/manifest.json \
    --output-dir /home/maria/Science/allen_np_dorsal_ventral_probe_classification \
    --min-channels-per-group 2 \
    --min-units-per-group 2 \
    --make-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)


# =============================================================================
# Anatomical prior labels
# =============================================================================

# Direct-ish mapping from Wang/Burkhalter visual cortical areas to Allen acronyms:
# V1  -> VISp
# LM  -> VISl
# LI  -> VISli
# AL  -> VISal
# RL  -> VISrl
# AM  -> VISam
# PM  -> VISpm
#
# P/POR are not always present as clean Neuropixels structure labels.
# If VISpor exists in your tables, we classify it as ventral visual.

STREAM_GROUPS = {
    "dorsal_stream_candidate_visual": {
        "VISal", "VISrl", "VISam", "VISpm",
    },

    "ventral_stream_candidate_visual": {
        "VISl", "VISli", "VISpor",
    },

    # VISp is special: the Wang graph can affiliate V1 with the ventral module,
    # but for functional analysis it is cleaner to call it shared/primary input.
    "shared_or_primary_visual": {
        "VISp", "VIS",
    },

    # Hippocampal/parahippocampal/context system.
    # These are downstream/context structures, not direct visual cortical stream nodes.
    "parahippocampal_context": {
        "CA1", "CA2", "CA3", "DG",
        "SUB", "POST", "PRE", "ProS", "HPF",
    },

    # Visual thalamic / higher-order relay structures.
    "visual_thalamus": {
        "LGd", "LGv", "LP", "LD", "POL",
    },

    # Orienting / action / salience-related visual and subcortical structures.
    "orienting_action_subcortical": {
        "SCop", "SCsg", "SCzo", "SCig", "SCiw",
        "NOT", "APN", "MB", "MRN", "CP",
    },

    # Other visual-ish labels that are real and potentially interesting,
    # but I would not force into dorsal/ventral unless you inspect them.
    "other_visual_or_multimodal": {
        "VISmma", "VISmmp",
        "APN", "OP", "LT", "Eth", "IGL",
    },
}


def classify_acronym(acronym: object) -> str:
    """Map an Allen structure acronym to a stream-candidate group."""
    if acronym is None or pd.isna(acronym):
        return "unknown"

    ac = str(acronym)
    if ac.lower() == "nan":
        return "unknown"

    for group_name, acronyms in STREAM_GROUPS.items():
        if ac in acronyms:
            return group_name

    return "other"


def normalize_index_name(df: pd.DataFrame, target_name: str) -> pd.DataFrame:
    """
    AllenSDK tables often store IDs in the index. This makes the ID a column
    with a stable name.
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
        "ecephys_probe_id",
        "probe_id",
        "ecephys_channel_id",
        "channel_id",
        "unit_id",
        "ecephys_unit_id",
    ]

    for c in candidates:
        if c in out.columns and target_name not in out.columns:
            out = out.rename(columns={c: target_name})
            break

    return out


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
            f"Could not find expected column in {table_name}. "
            f"Tried {candidates}. Available columns:\n{list(df.columns)}"
        )
    return col


def add_probe_session_columns(
    channels: pd.DataFrame,
    probes: pd.DataFrame,
) -> pd.DataFrame:
    """Merge probe/session metadata onto channels."""
    probe_id_col_probes = require_column(
        probes,
        ["ecephys_probe_id", "probe_id", "id"],
        "probes",
    )

    probe_id_col_channels = require_column(
        channels,
        ["ecephys_probe_id", "probe_id"],
        "channels",
    )

    keep_cols = [probe_id_col_probes]
    for c in [
        "ecephys_session_id",
        "session_id",
        "name",
        "description",
        "sampling_rate",
        "lfp_sampling_rate",
    ]:
        if c in probes.columns:
            keep_cols.append(c)

    probe_meta = probes[keep_cols].copy()
    probe_meta = probe_meta.rename(columns={probe_id_col_probes: "ecephys_probe_id"})

    out = channels.merge(
        probe_meta,
        left_on=probe_id_col_channels,
        right_on="ecephys_probe_id",
        how="left",
        suffixes=("", "_probe"),
    )

    # Avoid duplicate probe ID confusion.
    if probe_id_col_channels != "ecephys_probe_id" and probe_id_col_channels in out.columns:
        out = out.drop(columns=[probe_id_col_channels])

    return out


def classify_channels(channels: pd.DataFrame, probes: pd.DataFrame) -> pd.DataFrame:
    channels = normalize_index_name(channels, "ecephys_channel_id")
    probes = normalize_index_name(probes, "ecephys_probe_id")

    channels = add_probe_session_columns(channels, probes)

    acronym_col = require_column(
        channels,
        [
            "ecephys_structure_acronym",
            "structure_acronym",
            "channel__structure_acronym",
        ],
        "channels",
    )

    channels["structure_acronym_clean"] = channels[acronym_col].astype(str)
    channels.loc[
        channels["structure_acronym_clean"].isin(["nan", "None", ""]),
        "structure_acronym_clean",
    ] = np.nan

    channels["stream_group"] = channels["structure_acronym_clean"].apply(classify_acronym)

    return channels


def classify_units(
    units: pd.DataFrame,
    channels_classified: pd.DataFrame,
) -> pd.DataFrame:
    units = normalize_index_name(units, "unit_id")

    peak_col = require_column(
        units,
        ["peak_channel_id", "ecephys_channel_id", "channel_id"],
        "units",
    )

    channel_id_col = require_column(
        channels_classified,
        ["ecephys_channel_id", "channel_id"],
        "channels_classified",
    )

    keep = [
        channel_id_col,
        "ecephys_probe_id",
        "ecephys_session_id",
        "structure_acronym_clean",
        "stream_group",
    ]

    for c in [
        "probe_vertical_position",
        "probe_horizontal_position",
        "anterior_posterior_ccf_coordinate",
        "dorsal_ventral_ccf_coordinate",
        "left_right_ccf_coordinate",
    ]:
        if c in channels_classified.columns:
            keep.append(c)

    keep = [c for c in keep if c in channels_classified.columns]

    channel_meta = channels_classified[keep].drop_duplicates(channel_id_col).copy()

    units_out = units.merge(
        channel_meta,
        left_on=peak_col,
        right_on=channel_id_col,
        how="left",
        suffixes=("", "_channel"),
    )

    return units_out


def summarize_by_probe_channels(channels: pd.DataFrame) -> pd.DataFrame:
    probe_col = require_column(channels, ["ecephys_probe_id", "probe_id"], "channels")
    session_col = first_existing(channels.columns, ["ecephys_session_id", "session_id"])
    acronym_col = "structure_acronym_clean"

    group_cols = [probe_col]
    if session_col is not None:
        group_cols.insert(0, session_col)

    rows = []

    for key, df in channels.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)

        row = {}
        for col, value in zip(group_cols, key):
            row[col] = value

        row["n_channels_total"] = len(df)
        row["n_structures"] = df[acronym_col].nunique(dropna=True)
        row["structures"] = ",".join(sorted(df[acronym_col].dropna().unique()))

        counts = df["stream_group"].value_counts(dropna=False).to_dict()
        for group in sorted(set(STREAM_GROUPS.keys()) | {"other", "unknown"}):
            row[f"n_channels__{group}"] = int(counts.get(group, 0))

        present_groups = sorted([
            g for g, n in counts.items()
            if g not in {"other", "unknown"} and n > 0
        ])
        row["stream_groups_present"] = ",".join(present_groups)
        row["n_stream_groups_present"] = len(present_groups)

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_by_probe_units(units: pd.DataFrame) -> pd.DataFrame:
    probe_col = require_column(units, ["ecephys_probe_id", "probe_id"], "units_classified")
    session_col = first_existing(units.columns, ["ecephys_session_id", "session_id"])

    group_cols = [probe_col]
    if session_col is not None:
        group_cols.insert(0, session_col)

    rows = []

    for key, df in units.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)

        row = {}
        for col, value in zip(group_cols, key):
            row[col] = value

        row["n_units_total"] = len(df)
        row["n_structures_with_units"] = df["structure_acronym_clean"].nunique(dropna=True)
        row["unit_structures"] = ",".join(
            sorted(df["structure_acronym_clean"].dropna().unique())
        )

        counts = df["stream_group"].value_counts(dropna=False).to_dict()
        for group in sorted(set(STREAM_GROUPS.keys()) | {"other", "unknown"}):
            row[f"n_units__{group}"] = int(counts.get(group, 0))

        present_groups = sorted([
            g for g, n in counts.items()
            if g not in {"other", "unknown"} and n > 0
        ])
        row["unit_stream_groups_present"] = ",".join(present_groups)
        row["n_unit_stream_groups_present"] = len(present_groups)

        rows.append(row)

    return pd.DataFrame(rows)


def mark_interesting_probes(
    probe_summary: pd.DataFrame,
    prefix: str,
    min_per_group: int,
) -> pd.DataFrame:
    """
    Add boolean columns identifying probes that span combinations of interest.
    prefix should be either 'n_channels__' or 'n_units__'.
    """
    out = probe_summary.copy()

    def has(group: str) -> pd.Series:
        col = f"{prefix}{group}"
        if col not in out.columns:
            return pd.Series(False, index=out.index)
        return out[col].fillna(0).astype(int) >= min_per_group

    dorsal = has("dorsal_stream_candidate_visual")
    ventral = has("ventral_stream_candidate_visual")
    para = has("parahippocampal_context")
    thal = has("visual_thalamus")
    orient = has("orienting_action_subcortical")
    shared = has("shared_or_primary_visual")

    out["has_dorsal_visual"] = dorsal
    out["has_ventral_visual"] = ventral
    out["has_parahippocampal_context"] = para
    out["has_visual_thalamus"] = thal
    out["has_orienting_action_subcortical"] = orient
    out["has_shared_primary_visual"] = shared

    out["candidate_dorsal_plus_ventral_visual_probe"] = dorsal & ventral
    out["candidate_dorsal_plus_parahippocampal_probe"] = dorsal & para
    out["candidate_ventral_plus_parahippocampal_probe"] = ventral & para
    out["candidate_visual_plus_parahippocampal_probe"] = (dorsal | ventral | shared) & para
    out["candidate_visual_plus_orienting_probe"] = (dorsal | ventral | shared) & orient
    out["candidate_multi_system_probe"] = (
        dorsal.astype(int)
        + ventral.astype(int)
        + para.astype(int)
        + thal.astype(int)
        + orient.astype(int)
        + shared.astype(int)
    ) >= 2

    return out


def make_probe_depth_plots(
    channels: pd.DataFrame,
    probe_summary: pd.DataFrame,
    output_dir: Path,
    max_plots: int = 50,
):
    """
    Make simple per-probe channel-depth plots for multi-system probes.
    Uses probe_vertical_position when available; otherwise channel id order.
    """
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "probe_depth_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    probe_col = require_column(channels, ["ecephys_probe_id", "probe_id"], "channels")
    session_col = first_existing(channels.columns, ["ecephys_session_id", "session_id"])

    if "candidate_multi_system_probe" not in probe_summary.columns:
        return

    candidates = probe_summary[probe_summary["candidate_multi_system_probe"]].copy()

    if candidates.empty:
        print("[INFO] No multi-system probes found for plotting.")
        return

    candidates = candidates.head(max_plots)

    group_to_y = {
        "dorsal_stream_candidate_visual": 0,
        "ventral_stream_candidate_visual": 1,
        "shared_or_primary_visual": 2,
        "parahippocampal_context": 3,
        "visual_thalamus": 4,
        "orienting_action_subcortical": 5,
        "other_visual_or_multimodal": 6,
        "other": 7,
        "unknown": 8,
    }

    for _, row in candidates.iterrows():
        probe_id = row[probe_col]
        df = channels[channels[probe_col] == probe_id].copy()

        if session_col is not None and session_col in row.index:
            session_id = row[session_col]
            df = df[df[session_col] == session_id].copy()
        else:
            session_id = "unknown_session"

        if df.empty:
            continue

        if "probe_vertical_position" in df.columns:
            df["_depth"] = pd.to_numeric(df["probe_vertical_position"], errors="coerce")
        elif "dorsal_ventral_ccf_coordinate" in df.columns:
            df["_depth"] = pd.to_numeric(df["dorsal_ventral_ccf_coordinate"], errors="coerce")
        else:
            df["_depth"] = np.arange(len(df))

        df = df.sort_values("_depth")
        df["_group_y"] = df["stream_group"].map(group_to_y).fillna(group_to_y["other"])

        plt.figure(figsize=(8, 5))
        plt.scatter(df["_depth"], df["_group_y"], s=18)

        yticks = list(group_to_y.values())
        ylabels = list(group_to_y.keys())
        plt.yticks(yticks, ylabels)
        plt.xlabel("Probe depth / channel position")
        plt.ylabel("Stream-candidate group")
        plt.title(f"Session {session_id}, probe {probe_id}: channel stream labels")
        plt.tight_layout()

        safe_name = f"session_{session_id}_probe_{probe_id}_stream_depth.png"
        safe_name = str(safe_name).replace("/", "_")
        plt.savefig(plot_dir / safe_name, dpi=160)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to Allen Neuropixels manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where CSVs and plots will be written",
    )
    parser.add_argument(
        "--valid-units-only",
        action="store_true",
        help="Use AllenSDK valid-unit filtering for units",
    )
    parser.add_argument(
        "--min-channels-per-group",
        type=int,
        default=2,
        help="Minimum channels required for a group to count as present on a probe",
    )
    parser.add_argument(
        "--min-units-per-group",
        type=int,
        default=2,
        help="Minimum units required for a group to count as present on a probe",
    )
    parser.add_argument(
        "--make-plots",
        action="store_true",
        help="Write simple probe-depth plots for multi-system probes",
    )
    parser.add_argument(
        "--max-plots",
        type=int,
        default=50,
        help="Maximum number of per-probe plots to write",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Loading Allen Neuropixels metadata")
    print("=" * 100)

    cache = EcephysProjectCache.from_warehouse(manifest=args.manifest)

    probes = cache.get_probes()
    channels = cache.get_channels()
    units = cache.get_units(filter_by_validity=args.valid_units_only)

    probes = normalize_index_name(probes, "ecephys_probe_id")
    channels = normalize_index_name(channels, "ecephys_channel_id")
    units = normalize_index_name(units, "unit_id")

    print(f"Probes:   {len(probes):,}")
    print(f"Channels: {len(channels):,}")
    print(f"Units:    {len(units):,}")

    print("\n" + "=" * 100)
    print("Classifying channels and units")
    print("=" * 100)

    channels_classified = classify_channels(channels, probes)
    units_classified = classify_units(units, channels_classified)

    channels_path = output_dir / "channels_with_stream_candidate_labels.csv"
    units_path = output_dir / "units_with_stream_candidate_labels.csv"

    channels_classified.to_csv(channels_path, index=False)
    units_classified.to_csv(units_path, index=False)

    print(f"Saved channel labels: {channels_path}")
    print(f"Saved unit labels:    {units_path}")

    print("\nChannel stream-group counts:")
    print(channels_classified["stream_group"].value_counts(dropna=False).to_string())

    print("\nUnit stream-group counts:")
    print(units_classified["stream_group"].value_counts(dropna=False).to_string())

    print("\n" + "=" * 100)
    print("Summarizing probes")
    print("=" * 100)

    channel_probe_summary = summarize_by_probe_channels(channels_classified)
    unit_probe_summary = summarize_by_probe_units(units_classified)

    channel_probe_summary = mark_interesting_probes(
        channel_probe_summary,
        prefix="n_channels__",
        min_per_group=args.min_channels_per_group,
    )

    unit_probe_summary = mark_interesting_probes(
        unit_probe_summary,
        prefix="n_units__",
        min_per_group=args.min_units_per_group,
    )

    channel_summary_path = output_dir / "probe_summary_by_channels.csv"
    unit_summary_path = output_dir / "probe_summary_by_units.csv"

    channel_probe_summary.to_csv(channel_summary_path, index=False)
    unit_probe_summary.to_csv(unit_summary_path, index=False)

    print(f"Saved probe channel summary: {channel_summary_path}")
    print(f"Saved probe unit summary:    {unit_summary_path}")

    print("\nTop multi-system probes by channels:")
    display_cols = [
        c for c in [
            "ecephys_session_id",
            "ecephys_probe_id",
            "n_channels_total",
            "structures",
            "stream_groups_present",
            "candidate_dorsal_plus_ventral_visual_probe",
            "candidate_dorsal_plus_parahippocampal_probe",
            "candidate_ventral_plus_parahippocampal_probe",
            "candidate_visual_plus_parahippocampal_probe",
            "candidate_visual_plus_orienting_probe",
            "candidate_multi_system_probe",
        ]
        if c in channel_probe_summary.columns
    ]

    multi = channel_probe_summary[
        channel_probe_summary["candidate_multi_system_probe"]
    ].copy()

    if multi.empty:
        print("[INFO] No multi-system probes found under the current channel threshold.")
    else:
        print(multi[display_cols].head(30).to_string(index=False))

    print("\nTop multi-system probes by units:")
    display_cols_units = [
        c for c in [
            "ecephys_session_id",
            "ecephys_probe_id",
            "n_units_total",
            "unit_structures",
            "unit_stream_groups_present",
            "candidate_dorsal_plus_ventral_visual_probe",
            "candidate_dorsal_plus_parahippocampal_probe",
            "candidate_ventral_plus_parahippocampal_probe",
            "candidate_visual_plus_parahippocampal_probe",
            "candidate_visual_plus_orienting_probe",
            "candidate_multi_system_probe",
        ]
        if c in unit_probe_summary.columns
    ]

    multi_units = unit_probe_summary[
        unit_probe_summary["candidate_multi_system_probe"]
    ].copy()

    if multi_units.empty:
        print("[INFO] No multi-system probes found under the current unit threshold.")
    else:
        print(multi_units[display_cols_units].head(30).to_string(index=False))

    if args.make_plots:
        print("\n" + "=" * 100)
        print("Making probe-depth plots")
        print("=" * 100)

        make_probe_depth_plots(
            channels=channels_classified,
            probe_summary=channel_probe_summary,
            output_dir=output_dir,
            max_plots=args.max_plots,
        )

        print(f"Saved plots under: {output_dir / 'probe_depth_plots'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
'''
python classify_dorsal_ventral_neuropixels_probes.py \
  --manifest /media/maria/notsudata/AllenNeuropixels/manifest.json \
  --output-dir /home/maria/LFPExperiments/results/allen_np_dorsal_ventral_probe_classification \
  --valid-units-only \
  --min-channels-per-group 2 \
  --min-units-per-group 2 \
  --make-plots'''