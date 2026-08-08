#!/usr/bin/env python3
"""
Link Allen Brain Observatory Neuropixels sampled structures to
Allen Mouse Brain Connectivity Atlas projection profiles.

What this does
--------------
1. Loads Allen Visual Coding Neuropixels metadata via EcephysProjectCache.
2. Filters units/channels by session and optionally probe.
3. Finds the CCF / structure IDs sampled by the insertion.
4. For each sampled source structure, queries Allen Mouse Connectivity Atlas
   experiments with injections in that structure.
5. Summarizes projection signal to target structures.

Interpretation
--------------
This gives a region-level anatomical projection prior:

    "This Neuropixels insertion sampled VISp / VISl / LGd / etc.
     What regions do tracer experiments from those source structures project to?"

It does NOT identify the projection targets of individual recorded units.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)
from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache


# -----------------------------
# Helpers
# -----------------------------

def first_existing(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


def normalize_index_name(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Move index into a stable named column if needed."""
    out = df.copy()
    if out.index.name is None:
        out.index.name = name
    if name not in out.columns:
        out = out.reset_index().rename(columns={out.index.name or "index": name})
    return out


def get_structure_maps(structure_tree):
    """Return dictionaries for structure acronym/name lookup."""
    structures = structure_tree.nodes()
    by_id = {}
    by_acronym = {}

    for s in structures:
        sid = int(s["id"])
        by_id[sid] = s
        by_acronym[s["acronym"]] = s

    return by_id, by_acronym


def add_ancestor_ids(structure_tree, structure_id: int) -> list[int]:
    """
    Return ancestor path IDs for a structure.
    Useful when a very fine structure has no direct injection experiments.
    """
    try:
        ancestors = structure_tree.ancestor_ids([int(structure_id)])[0]
        return [int(x) for x in ancestors]
    except Exception:
        return []


def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")


# -----------------------------
# Neuropixels side
# -----------------------------

def load_neuropixels_sampled_structures(
    manifest_path: str,
    session_id: int,
    probe_id: Optional[int] = None,
    valid_units_only: bool = True,
    min_units_per_structure: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return:
      sampled_structures: one row per sampled structure
      units_with_channels: unit metadata merged with peak-channel CCF metadata
    """

    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

    print("Loading Allen Neuropixels metadata...")
    units = cache.get_units(filter_by_validity=valid_units_only)
    channels = cache.get_channels()
    probes = cache.get_probes()

    units = normalize_index_name(units, "unit_id")
    channels = normalize_index_name(channels, "ecephys_channel_id")
    probes = normalize_index_name(probes, "ecephys_probe_id")

    # Filter probes by session.
    if "ecephys_session_id" not in probes.columns:
        raise ValueError(
            "Could not find ecephys_session_id in probes table. "
            "Inspect cache.get_probes().columns."
        )

    session_probes = probes[probes["ecephys_session_id"] == session_id].copy()

    if probe_id is not None:
        session_probes = session_probes[
            session_probes["ecephys_probe_id"] == int(probe_id)
        ].copy()

    if session_probes.empty:
        raise ValueError(
            f"No probes found for session_id={session_id}, probe_id={probe_id}."
        )

    probe_ids = set(session_probes["ecephys_probe_id"].astype(int))

    # Filter units to selected session/probes.
    if "ecephys_session_id" in units.columns:
        units = units[units["ecephys_session_id"] == session_id].copy()

    if "ecephys_probe_id" in units.columns:
        units = units[units["ecephys_probe_id"].astype(int).isin(probe_ids)].copy()

    if units.empty:
        raise ValueError("No units found after filtering session/probe.")

    # Find the unit -> peak channel link.
    unit_channel_col = first_existing(
        units.columns,
        [
            "peak_channel_id",
            "ecephys_channel_id",
            "channel_id",
        ],
    )

    if unit_channel_col is None:
        raise ValueError(
            "Could not find unit peak-channel column. "
            f"Unit columns are:\n{list(units.columns)}"
        )

    channel_id_col = "ecephys_channel_id"

    # Prefix channel columns so we don't collide with unit columns.
    channel_meta = channels.copy()
    channel_meta = channel_meta.add_prefix("channel__")
    channel_meta = channel_meta.rename(
        columns={f"channel__{channel_id_col}": channel_id_col}
    )

    units_with_channels = units.merge(
        channel_meta,
        left_on=unit_channel_col,
        right_on=channel_id_col,
        how="left",
    )

    # Pick structure columns. Prefer channel-side structure because it is tied
    # to the peak channel location.
    structure_id_col = first_existing(
        units_with_channels.columns,
        [
            "channel__structure_id",
            "structure_id",
            "channel__ecephys_structure_id",
        ],
    )

    structure_acronym_col = first_existing(
        units_with_channels.columns,
        [
            "channel__structure_acronym",
            "structure_acronym",
            "ecephys_structure_acronym",
        ],
    )

    if structure_id_col is None and structure_acronym_col is None:
        raise ValueError(
            "Could not find structure ID or acronym columns after merging. "
            "Inspect units/channels columns."
        )

    # CCF coordinate columns vary a little by SDK version.
    ap_col = first_existing(
        units_with_channels.columns,
        [
            "channel__anterior_posterior_ccf_coordinate",
            "anterior_posterior_ccf_coordinate",
        ],
    )
    dv_col = first_existing(
        units_with_channels.columns,
        [
            "channel__dorsal_ventral_ccf_coordinate",
            "dorsal_ventral_ccf_coordinate",
        ],
    )
    lr_col = first_existing(
        units_with_channels.columns,
        [
            "channel__left_right_ccf_coordinate",
            "left_right_ccf_coordinate",
        ],
    )

    # Build sampled structure summary.
    df = units_with_channels.copy()

    if structure_id_col is not None:
        df["_structure_id"] = safe_numeric(df[structure_id_col]).astype("Int64")
    else:
        df["_structure_id"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    if structure_acronym_col is not None:
        df["_structure_acronym"] = df[structure_acronym_col].astype(str)
    else:
        df["_structure_acronym"] = "unknown"

    valid = df[
        df["_structure_acronym"].notna()
        & (df["_structure_acronym"] != "nan")
        & (df["_structure_acronym"] != "unknown")
    ].copy()

    group_cols = ["_structure_acronym", "_structure_id"]

    agg = {
        "unit_id": "count",
    }

    for c in [ap_col, dv_col, lr_col]:
        if c is not None:
            agg[c] = ["mean", "min", "max"]

    sampled = valid.groupby(group_cols, dropna=False).agg(agg)
    sampled.columns = [
        "__".join([str(x) for x in col if x != ""]) for col in sampled.columns
    ]
    sampled = sampled.reset_index()
    sampled = sampled.rename(
        columns={
            "_structure_acronym": "source_acronym",
            "_structure_id": "source_structure_id",
            "unit_id__count": "n_units",
        }
    )

    sampled = sampled[sampled["n_units"] >= min_units_per_structure].copy()
    sampled = sampled.sort_values("n_units", ascending=False)

    return sampled, units_with_channels


# -----------------------------
# Connectivity side
# -----------------------------

def get_projection_summary_for_source(
    mcc: MouseConnectivityCache,
    structure_tree,
    source_structure_id: int,
    source_acronym: str,
    cre: Optional[bool] = False,
    hemisphere_ids: Optional[list[int]] = None,
    include_descendants_for_injection: bool = True,
    include_descendants_for_targets: bool = False,
    top_n_targets: int = 25,
    min_projection_density: float = 0.0,
    fallback_to_ancestors: bool = True,
) -> pd.DataFrame:
    """
    Query Mouse Connectivity Atlas experiments injected in a source structure,
    then summarize projection signal to target structures.

    cre:
      False = wild-type / non-Cre experiments only
      True = Cre-positive experiments only
      None = all experiments

    hemisphere_ids:
      None = all hemispheres available
      [3] = both hemispheres
      [1, 2] = left and right records
    """

    by_id, _ = get_structure_maps(structure_tree)

    candidate_source_ids = [int(source_structure_id)]

    if fallback_to_ancestors:
        # If no experiment exists for a fine structure, try ancestors from
        # fine -> coarse. We exclude root-ish IDs later by behavior.
        ancestors = add_ancestor_ids(structure_tree, int(source_structure_id))
        # ancestor_ids often includes the structure itself and ancestors.
        for sid in ancestors:
            if sid not in candidate_source_ids:
                candidate_source_ids.append(int(sid))

    selected_experiments = []
    selected_source_id = None
    selected_source_acronym = source_acronym

    for sid in candidate_source_ids:
        try:
            experiments = mcc.get_experiments(
                cre=cre,
                injection_structure_ids=[sid],
            )
        except TypeError:
            # Older AllenSDK versions may not accept all kwargs identically.
            experiments = mcc.get_experiments(
                injection_structure_ids=[sid],
            )

        if len(experiments) > 0:
            selected_experiments = experiments
            selected_source_id = sid
            selected_source_acronym = by_id.get(sid, {}).get(
                "acronym", str(sid)
            )
            break

    if len(selected_experiments) == 0:
        return pd.DataFrame(
            {
                "source_acronym": [source_acronym],
                "source_structure_id": [source_structure_id],
                "matched_injection_acronym": [pd.NA],
                "matched_injection_structure_id": [pd.NA],
                "n_experiments": [0],
                "target_acronym": [pd.NA],
                "target_structure_id": [pd.NA],
                "mean_projection_density": [np.nan],
                "mean_projection_energy": [np.nan],
                "mean_normalized_projection_volume": [np.nan],
            }
        )

    experiment_ids = [int(e["id"]) for e in selected_experiments]

    unionizes = mcc.get_structure_unionizes(
        experiment_ids=experiment_ids,
        is_injection=False,
        structure_ids=None,
        include_descendants=include_descendants_for_targets,
        hemisphere_ids=hemisphere_ids,
    )

    if unionizes.empty:
        return pd.DataFrame()

    # Remove rows with zero-ish projection if requested.
    for c in [
        "projection_density",
        "projection_energy",
        "normalized_projection_volume",
    ]:
        if c in unionizes.columns:
            unionizes[c] = pd.to_numeric(unionizes[c], errors="coerce")

    if "projection_density" in unionizes.columns:
        unionizes = unionizes[
            unionizes["projection_density"].fillna(0.0) >= min_projection_density
        ].copy()

    if unionizes.empty:
        return pd.DataFrame()

    # Add target acronyms.
    def struct_acronym(sid):
        try:
            return by_id.get(int(sid), {}).get("acronym", str(sid))
        except Exception:
            return str(sid)

    unionizes["target_acronym"] = unionizes["structure_id"].apply(struct_acronym)

    summary = (
        unionizes.groupby(["structure_id", "target_acronym"], dropna=False)
        .agg(
            n_experiments=("experiment_id", "nunique"),
            mean_projection_density=("projection_density", "mean"),
            median_projection_density=("projection_density", "median"),
            mean_projection_energy=("projection_energy", "mean"),
            median_projection_energy=("projection_energy", "median"),
            mean_normalized_projection_volume=(
                "normalized_projection_volume",
                "mean",
            ),
            median_normalized_projection_volume=(
                "normalized_projection_volume",
                "median",
            ),
        )
        .reset_index()
        .rename(columns={"structure_id": "target_structure_id"})
    )

    summary.insert(0, "source_acronym", source_acronym)
    summary.insert(1, "source_structure_id", int(source_structure_id))
    summary.insert(2, "matched_injection_acronym", selected_source_acronym)
    summary.insert(3, "matched_injection_structure_id", int(selected_source_id))
    summary.insert(4, "n_injection_experiments", len(experiment_ids))

    summary = summary.sort_values(
        ["mean_projection_density", "mean_projection_energy"],
        ascending=False,
    )

    return summary.head(top_n_targets)


def link_neuropixels_to_connectivity(
    ecephys_manifest: str,
    connectivity_manifest: str,
    session_id: int,
    probe_id: Optional[int],
    output_dir: str,
    valid_units_only: bool,
    min_units_per_structure: int,
    cre: Optional[bool],
    top_n_targets: int,
    min_projection_density: float,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sampled, units_with_channels = load_neuropixels_sampled_structures(
        manifest_path=ecephys_manifest,
        session_id=session_id,
        probe_id=probe_id,
        valid_units_only=valid_units_only,
        min_units_per_structure=min_units_per_structure,
    )

    sampled_path = output_dir / "neuropixels_sampled_structures.csv"
    units_path = output_dir / "neuropixels_units_with_peak_channel_ccf.csv"

    sampled.to_csv(sampled_path, index=False)
    units_with_channels.to_csv(units_path, index=False)

    print("\nSampled structures:")
    print(sampled[["source_acronym", "source_structure_id", "n_units"]])

    print("\nLoading Mouse Connectivity Atlas cache...")
    mcc = MouseConnectivityCache(
        resolution=25,
        manifest_file=connectivity_manifest,
    )
    structure_tree = mcc.get_structure_tree()

    all_projection_summaries = []

    for _, row in sampled.iterrows():
        sid = row["source_structure_id"]

        if pd.isna(sid):
            print(f"Skipping {row['source_acronym']} because structure_id is NA.")
            continue

        print(
            f"\nQuerying connectivity for source "
            f"{row['source_acronym']} ({int(sid)})..."
        )

        proj = get_projection_summary_for_source(
            mcc=mcc,
            structure_tree=structure_tree,
            source_structure_id=int(sid),
            source_acronym=str(row["source_acronym"]),
            cre=cre,
            hemisphere_ids=None,
            include_descendants_for_injection=True,
            include_descendants_for_targets=False,
            top_n_targets=top_n_targets,
            min_projection_density=min_projection_density,
            fallback_to_ancestors=True,
        )

        if not proj.empty:
            proj.insert(2, "n_units_sampled", int(row["n_units"]))
            all_projection_summaries.append(proj)

    if len(all_projection_summaries) == 0:
        print("No projection summaries found.")
        return

    linked = pd.concat(all_projection_summaries, ignore_index=True)

    linked_path = output_dir / "neuropixels_structure_to_connectivity_targets.csv"
    linked.to_csv(linked_path, index=False)

    print("\nSaved:")
    print(f"  {sampled_path}")
    print(f"  {units_path}")
    print(f"  {linked_path}")

    print("\nTop linked projections:")
    cols = [
        "source_acronym",
        "n_units_sampled",
        "matched_injection_acronym",
        "n_injection_experiments",
        "target_acronym",
        "mean_projection_density",
        "mean_projection_energy",
        "mean_normalized_projection_volume",
    ]
    existing_cols = [c for c in cols if c in linked.columns]
    print(linked[existing_cols].head(40).to_string(index=False))


# -----------------------------
# CLI
# -----------------------------

def parse_cre(value: str) -> Optional[bool]:
    value = value.lower().strip()
    if value in {"false", "non_cre", "wildtype", "wt"}:
        return False
    if value in {"true", "cre"}:
        return True
    if value in {"none", "all", "any"}:
        return None
    raise argparse.ArgumentTypeError(
        "cre must be one of: false/non_cre/wildtype/wt, true/cre, none/all/any"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ecephys-manifest",
        type=str,
        required=True,
        help="Path to Allen Neuropixels EcephysProjectCache manifest.json",
    )
    parser.add_argument(
        "--connectivity-manifest",
        type=str,
        required=True,
        help="Path to MouseConnectivityCache manifest.json",
    )
    parser.add_argument(
        "--session-id",
        type=int,
        required=True,
        help="Allen Neuropixels ecephys_session_id",
    )
    parser.add_argument(
        "--probe-id",
        type=int,
        default=None,
        help="Optional ecephys_probe_id. If omitted, use all probes in session.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./allen_np_connectivity_link",
    )
    parser.add_argument(
        "--include-invalid-units",
        action="store_true",
        help="By default only valid units are loaded. Use this to include invalid units.",
    )
    parser.add_argument(
        "--min-units-per-structure",
        type=int,
        default=3,
        help="Ignore sampled structures with fewer units than this.",
    )
    parser.add_argument(
        "--cre",
        type=parse_cre,
        default=False,
        help=(
            "Connectivity experiments to use: false/non_cre/wt, true/cre, or all/none. "
            "Default false = wild-type/non-Cre."
        ),
    )
    parser.add_argument(
        "--top-n-targets",
        type=int,
        default=25,
        help="Top target structures to keep per sampled source structure.",
    )
    parser.add_argument(
        "--min-projection-density",
        type=float,
        default=0.0,
        help="Filter target structures below this mean projection density threshold.",
    )

    args = parser.parse_args()

    link_neuropixels_to_connectivity(
        ecephys_manifest=args.ecephys_manifest,
        connectivity_manifest=args.connectivity_manifest,
        session_id=args.session_id,
        probe_id=args.probe_id,
        output_dir=args.output_dir,
        valid_units_only=not args.include_invalid_units,
        min_units_per_structure=args.min_units_per_structure,
        cre=args.cre,
        top_n_targets=args.top_n_targets,
        min_projection_density=args.min_projection_density,
    )


if __name__ == "__main__":
    main()

'''
python link_allen_neuropixels_to_connectivity.py \
  --ecephys-manifest /media/maria/notsudata/AllenNeuropixels/manifest.json \
  --connectivity-manifest /media/maria/notsudata/AllenMouseConnectivity/manifest.json \
  --session-id 831882777 \
  --output-dir /home/maria/Science/allen_np_connectivity_link \
  --cre false \
  --top-n-targets 30

'''