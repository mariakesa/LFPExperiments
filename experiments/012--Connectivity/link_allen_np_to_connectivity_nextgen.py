#!/usr/bin/env python3
"""
Next-generation linker:

Allen Visual Coding Neuropixels sampled structures
        ↓
Allen Mouse Connectivity Atlas injection experiments
        ↓
projection target summaries

Main goal
---------
Build anatomical priors for communication-subspace analysis.

This script avoids silently replacing fine visual areas such as VISrl/VISpm/VISal
with huge ancestors like Isocortex.

Every connectivity match gets a match_quality label:

    exact
    acronym_metadata
    descendant
    ancestor_fallback
    no_match

Recommended thesis-safe mode:
    --cre all --allow-acronym-search --allow-descendant-search --write-visual-diagnostics

Interpretation
--------------
This gives region-level anatomical priors from tracer experiments.
It does NOT prove the projection targets of individual recorded units.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Iterable

import numpy as np
import pandas as pd

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)
from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache


# =============================================================================
# Generic helpers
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
            f"Could not find expected column in {table_name}. "
            f"Tried: {candidates}\n"
            f"Available columns:\n{list(df.columns)}"
        )
    return col


def normalize_index_name(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Move index into a stable named column if needed.

    AllenSDK tables often come with IDs as the index. Depending on pandas/SDK
    version, reset_index() may call that column 'id', 'index', or preserve the
    original index name. This helper standardizes it.
    """
    out = df.copy()

    if name in out.columns:
        return out

    old_index_name = out.index.name

    out = out.reset_index()

    if name in out.columns:
        return out

    rename_candidates = []

    if old_index_name is not None:
        rename_candidates.append(old_index_name)

    rename_candidates.extend(
        [
            "index",
            "id",
            "unit_id",
            "ecephys_unit_id",
            "probe_id",
            "ecephys_probe_id",
            "channel_id",
            "ecephys_channel_id",
        ]
    )

    for c in rename_candidates:
        if c in out.columns and name not in out.columns:
            out = out.rename(columns={c: name})
            break

    return out


def parse_cre_arg(value: str) -> Optional[bool]:
    value = value.lower().strip()
    if value in {"false", "non_cre", "non-cre", "wildtype", "wt"}:
        return False
    if value in {"true", "cre"}:
        return True
    if value in {"none", "all", "any"}:
        return None
    raise argparse.ArgumentTypeError(
        "cre must be one of: false/non_cre/wt, true/cre, all/none/any"
    )


def safe_numeric(s):
    return pd.to_numeric(s, errors="coerce")


def comma_set(value: Optional[str]) -> set[str]:
    if value is None or value.strip() == "":
        return set()
    return {x.strip() for x in value.split(",") if x.strip()}


# =============================================================================
# Structure tree helpers
# =============================================================================

def get_structure_maps(structure_tree):
    structures = structure_tree.nodes()
    by_id = {}
    by_acronym = {}
    by_name = {}

    for s in structures:
        sid = int(s["id"])
        by_id[sid] = s
        by_acronym[str(s["acronym"])] = s
        by_name[str(s["name"])] = s

    return by_id, by_acronym, by_name


def get_descendant_ids(structure_tree, structure_id: int) -> list[int]:
    """
    Return descendant IDs.

    AllenSDK structure_tree methods vary slightly by version, so this tries
    descendant_ids first and then falls back to recursive child traversal.
    """
    sid = int(structure_id)

    if hasattr(structure_tree, "descendant_ids"):
        try:
            desc = structure_tree.descendant_ids([sid])[0]
            return sorted({int(x) for x in desc if int(x) != sid})
        except Exception:
            pass

    out = []

    def walk(x):
        try:
            children = structure_tree.child_ids([int(x)])[0]
        except Exception:
            children = []
        for c in children:
            c = int(c)
            out.append(c)
            walk(c)

    walk(sid)
    return sorted(set(out))


def get_ancestor_ids_fine_to_coarse(structure_tree, structure_id: int) -> list[int]:
    """
    Return ancestors ordered from nearest/fine to coarser.
    Excludes the structure itself if present.
    """
    sid = int(structure_id)
    try:
        ancestors = structure_tree.ancestor_ids([sid])[0]
        ancestors = [int(x) for x in ancestors]
    except Exception:
        return []

    ancestors = [x for x in ancestors if x != sid]
    return list(reversed(ancestors))


def get_structure_acronym(by_id: dict, sid) -> str:
    try:
        return str(by_id.get(int(sid), {}).get("acronym", sid))
    except Exception:
        return str(sid)


# =============================================================================
# Neuropixels side
# =============================================================================

def load_neuropixels_sampled_structures(
    ecephys_manifest: str,
    session_id: int,
    probe_id: Optional[int],
    valid_units_only: bool,
    min_units_per_structure: int,
    debug_tables: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Allen Neuropixels unit/channel/probe metadata and summarize which
    structures were sampled by peak channels.
    """

    cache = EcephysProjectCache.from_warehouse(manifest=ecephys_manifest)

    print("Loading Allen Neuropixels metadata...")
    units = cache.get_units(filter_by_validity=valid_units_only)
    channels = cache.get_channels()
    probes = cache.get_probes()

    units = normalize_index_name(units, "unit_id")
    channels = normalize_index_name(channels, "ecephys_channel_id")
    probes = normalize_index_name(probes, "ecephys_probe_id")

    if debug_tables:
        print("\nUNITS COLUMNS:")
        print(units.columns.tolist())
        print(units.head())

        print("\nCHANNELS COLUMNS:")
        print(channels.columns.tolist())
        print(channels.head())

        print("\nPROBES COLUMNS:")
        print(probes.columns.tolist())
        print(probes.head())

    probe_id_col = require_column(
        probes,
        ["ecephys_probe_id", "id", "probe_id"],
        "probes",
    )

    session_id_col = require_column(
        probes,
        ["ecephys_session_id", "session_id"],
        "probes",
    )

    session_probes = probes[
        probes[session_id_col].astype(int) == int(session_id)
    ].copy()

    if probe_id is not None:
        session_probes = session_probes[
            session_probes[probe_id_col].astype(int) == int(probe_id)
        ].copy()

    if session_probes.empty:
        raise ValueError(
            f"No probes found for session_id={session_id}, probe_id={probe_id}.\n"
            f"Probe ID column used: {probe_id_col}\n"
            f"Session ID column used: {session_id_col}\n"
            f"Available probes columns:\n{list(probes.columns)}"
        )

    selected_probe_ids = set(session_probes[probe_id_col].astype(int))

    # -------------------------------------------------------------------------
    # Filter units to selected session/probe.
    # -------------------------------------------------------------------------
    unit_session_col = first_existing(
        units.columns,
        ["ecephys_session_id", "session_id"],
    )

    if unit_session_col is not None:
        units = units[units[unit_session_col].astype(int) == int(session_id)].copy()

    unit_probe_col = first_existing(
        units.columns,
        ["ecephys_probe_id", "probe_id"],
    )

    if unit_probe_col is not None:
        units = units[
            units[unit_probe_col].astype(int).isin(selected_probe_ids)
        ].copy()
    else:
        print(
            "[WARN] Could not find probe ID column in units table. "
            "Filtering by session only, not by probe."
        )

    if units.empty:
        raise ValueError("No units found after session/probe filtering.")

    unit_channel_col = first_existing(
        units.columns,
        ["peak_channel_id", "ecephys_channel_id", "channel_id"],
    )

    if unit_channel_col is None:
        raise ValueError(
            "Could not find unit peak-channel column. "
            f"Unit columns:\n{list(units.columns)}"
        )

    channel_id_col = require_column(
        channels,
        ["ecephys_channel_id", "id", "channel_id"],
        "channels",
    )

    # Prefix channel columns so unit/channel names do not collide.
    channel_meta = channels.copy()
    channel_meta = channel_meta.add_prefix("channel__")
    channel_meta = channel_meta.rename(
        columns={f"channel__{channel_id_col}": "ecephys_channel_id"}
    )

    units_with_channels = units.merge(
        channel_meta,
        left_on=unit_channel_col,
        right_on="ecephys_channel_id",
        how="left",
    )

    structure_id_col = first_existing(
        units_with_channels.columns,
        [
            "channel__structure_id",
            "structure_id",
            "channel__ecephys_structure_id",
            "ecephys_structure_id",
        ],
    )

    structure_acronym_col = first_existing(
        units_with_channels.columns,
        [
            "channel__structure_acronym",
            "structure_acronym",
            "ecephys_structure_acronym",
            "channel__ecephys_structure_acronym",
        ],
    )

    if structure_id_col is None and structure_acronym_col is None:
        raise ValueError(
            "Could not find structure columns after merging unit/channel tables.\n"
            f"Merged columns:\n{list(units_with_channels.columns)}"
        )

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

    ap_col = first_existing(
        valid.columns,
        [
            "channel__anterior_posterior_ccf_coordinate",
            "anterior_posterior_ccf_coordinate",
        ],
    )
    dv_col = first_existing(
        valid.columns,
        [
            "channel__dorsal_ventral_ccf_coordinate",
            "dorsal_ventral_ccf_coordinate",
        ],
    )
    lr_col = first_existing(
        valid.columns,
        [
            "channel__left_right_ccf_coordinate",
            "left_right_ccf_coordinate",
        ],
    )

    group_cols = ["_structure_acronym", "_structure_id"]

    agg = {"unit_id": "count"}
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


# =============================================================================
# Connectivity side: experiment matching
# =============================================================================

def get_experiments_safe(
    mcc: MouseConnectivityCache,
    cre: Optional[bool],
    injection_structure_ids: Optional[list[int]] = None,
) -> pd.DataFrame:
    """
    Return Mouse Connectivity experiment metadata as dataframe.
    Handles small AllenSDK API differences.
    """
    kwargs = {"dataframe": True}

    if cre is not None:
        kwargs["cre"] = cre

    if injection_structure_ids is not None:
        kwargs["injection_structure_ids"] = injection_structure_ids

    try:
        exps = mcc.get_experiments(**kwargs)
    except TypeError:
        kwargs.pop("dataframe", None)
        try:
            exps = mcc.get_experiments(**kwargs)
        except TypeError:
            kwargs.pop("cre", None)
            exps = mcc.get_experiments(**kwargs)

    if isinstance(exps, list):
        exps = pd.DataFrame(exps)

    if exps is None:
        return pd.DataFrame()

    return exps.copy()


def experiment_id_list(experiments: pd.DataFrame) -> list[int]:
    if experiments.empty:
        return []

    exp_id_col = first_existing(
        experiments.columns,
        ["id", "experiment_id", "section_data_set_id"],
    )

    if exp_id_col is None:
        raise ValueError(
            "Could not find experiment ID column in connectivity experiments.\n"
            f"Columns:\n{list(experiments.columns)}"
        )

    return sorted(set(experiments[exp_id_col].astype(int).tolist()))


def find_experiments_for_source(
    mcc: MouseConnectivityCache,
    structure_tree,
    source_structure_id: int,
    source_acronym: str,
    cre: Optional[bool],
    allow_acronym_search: bool,
    allow_descendant_search: bool,
    allow_ancestor_fallback: bool,
    max_ancestor_steps: int,
    broad_acronyms: set[str],
) -> tuple[pd.DataFrame, dict]:
    """
    Find injection experiments for a source structure with clear provenance.

    Match order:
        1. exact structure ID
        2. acronym/name metadata search
        3. descendants
        4. ancestors, if allowed
    """

    by_id, _, _ = get_structure_maps(structure_tree)

    sid = int(source_structure_id)
    source_acronym = str(source_acronym)

    # -------------------------------------------------------------------------
    # 1. Exact injection-structure ID match
    # -------------------------------------------------------------------------
    exact = get_experiments_safe(
        mcc=mcc,
        cre=cre,
        injection_structure_ids=[sid],
    )

    if len(exact) > 0:
        return exact, {
            "match_quality": "exact",
            "matched_injection_acronym": source_acronym,
            "matched_injection_structure_id": sid,
            "match_note": "Exact injection_structure_ids match.",
        }

    # -------------------------------------------------------------------------
    # 2. Metadata search by acronym/name
    # -------------------------------------------------------------------------
    if allow_acronym_search:
        all_exps = get_experiments_safe(
            mcc=mcc,
            cre=cre,
            injection_structure_ids=None,
        )

        if len(all_exps) > 0:
            search_cols = [
                c for c in [
                    "structure_abbrev",
                    "structure_name",
                    "injection_structures",
                    "primary_injection_structure",
                    "transgenic_line",
                    "transgenic_line_name",
                    "name",
                ]
                if c in all_exps.columns
            ]

            if search_cols:
                mask = pd.Series(False, index=all_exps.index)

                for c in search_cols:
                    mask = mask | all_exps[c].astype(str).str.contains(
                        source_acronym,
                        case=False,
                        na=False,
                        regex=False,
                    )

                meta = all_exps[mask].copy()

                if len(meta) > 0:
                    return meta, {
                        "match_quality": "acronym_metadata",
                        "matched_injection_acronym": source_acronym,
                        "matched_injection_structure_id": sid,
                        "match_note": (
                            "No exact ID match; found experiments by acronym/name "
                            "metadata search."
                        ),
                    }

    # -------------------------------------------------------------------------
    # 3. Descendant search
    # -------------------------------------------------------------------------
    if allow_descendant_search:
        descendant_ids = get_descendant_ids(structure_tree, sid)

        if descendant_ids:
            desc = get_experiments_safe(
                mcc=mcc,
                cre=cre,
                injection_structure_ids=descendant_ids,
            )

            if len(desc) > 0:
                return desc, {
                    "match_quality": "descendant",
                    "matched_injection_acronym": source_acronym,
                    "matched_injection_structure_id": sid,
                    "match_note": (
                        "No exact match; used injections in descendant structures."
                    ),
                }

    # -------------------------------------------------------------------------
    # 4. Ancestor fallback, explicitly marked and bounded
    # -------------------------------------------------------------------------
    if allow_ancestor_fallback:
        ancestors = get_ancestor_ids_fine_to_coarse(structure_tree, sid)
        ancestors = ancestors[:max_ancestor_steps]

        for anc_id in ancestors:
            anc = by_id.get(int(anc_id), {})
            anc_acronym = str(anc.get("acronym", anc_id))

            if anc_acronym in broad_acronyms:
                continue

            anc_exps = get_experiments_safe(
                mcc=mcc,
                cre=cre,
                injection_structure_ids=[int(anc_id)],
            )

            if len(anc_exps) > 0:
                return anc_exps, {
                    "match_quality": "ancestor_fallback",
                    "matched_injection_acronym": anc_acronym,
                    "matched_injection_structure_id": int(anc_id),
                    "match_note": (
                        f"No exact/metadata/descendant match; used ancestor "
                        f"{anc_acronym}."
                    ),
                }

    # -------------------------------------------------------------------------
    # No match
    # -------------------------------------------------------------------------
    return pd.DataFrame(), {
        "match_quality": "no_match",
        "matched_injection_acronym": pd.NA,
        "matched_injection_structure_id": pd.NA,
        "match_note": "No connectivity experiments found under selected matching rules.",
    }


# =============================================================================
# Connectivity side: projection summaries
# =============================================================================

def summarize_projection_targets(
    mcc: MouseConnectivityCache,
    structure_tree,
    experiments: pd.DataFrame,
    source_acronym: str,
    source_structure_id: int,
    n_units_sampled: int,
    match_info: dict,
    top_n_targets: int,
    min_projection_density: float,
    include_descendants_for_targets: bool,
    hemisphere_ids: Optional[list[int]],
    exclude_target_acronyms: set[str],
) -> pd.DataFrame:
    by_id, _, _ = get_structure_maps(structure_tree)

    if experiments.empty:
        return pd.DataFrame([{
            "source_acronym": source_acronym,
            "source_structure_id": source_structure_id,
            "n_units_sampled": n_units_sampled,
            **match_info,
            "n_injection_experiments": 0,
            "target_acronym": pd.NA,
            "target_structure_id": pd.NA,
            "mean_projection_density": np.nan,
            "median_projection_density": np.nan,
            "mean_projection_energy": np.nan,
            "median_projection_energy": np.nan,
            "mean_normalized_projection_volume": np.nan,
            "median_normalized_projection_volume": np.nan,
        }])

    experiment_ids = experiment_id_list(experiments)

    try:
        unionizes = mcc.get_structure_unionizes(
            experiment_ids=experiment_ids,
            is_injection=False,
            include_descendants=include_descendants_for_targets,
            hemisphere_ids=hemisphere_ids,
        )
    except TypeError:
        unionizes = mcc.get_structure_unionizes(
            experiment_ids=experiment_ids,
            is_injection=False,
        )

    if unionizes.empty:
        return pd.DataFrame([{
            "source_acronym": source_acronym,
            "source_structure_id": source_structure_id,
            "n_units_sampled": n_units_sampled,
            **match_info,
            "n_injection_experiments": len(experiment_ids),
            "target_acronym": pd.NA,
            "target_structure_id": pd.NA,
            "mean_projection_density": np.nan,
            "median_projection_density": np.nan,
            "mean_projection_energy": np.nan,
            "median_projection_energy": np.nan,
            "mean_normalized_projection_volume": np.nan,
            "median_normalized_projection_volume": np.nan,
        }])

    for c in [
        "projection_density",
        "projection_energy",
        "normalized_projection_volume",
    ]:
        if c in unionizes.columns:
            unionizes[c] = pd.to_numeric(unionizes[c], errors="coerce")

    unionizes["target_acronym"] = unionizes["structure_id"].apply(
        lambda x: get_structure_acronym(by_id, x)
    )

    if exclude_target_acronyms:
        unionizes = unionizes[
            ~unionizes["target_acronym"].isin(exclude_target_acronyms)
        ].copy()

    if "projection_density" in unionizes.columns:
        unionizes = unionizes[
            unionizes["projection_density"].fillna(0.0) >= min_projection_density
        ].copy()

    if unionizes.empty:
        return pd.DataFrame()

    summary = (
        unionizes.groupby(["structure_id", "target_acronym"], dropna=False)
        .agg(
            n_unionize_experiments=("experiment_id", "nunique"),
            mean_projection_density=("projection_density", "mean"),
            median_projection_density=("projection_density", "median"),
            mean_projection_energy=("projection_energy", "mean"),
            median_projection_energy=("projection_energy", "median"),
            mean_normalized_projection_volume=("normalized_projection_volume", "mean"),
            median_normalized_projection_volume=("normalized_projection_volume", "median"),
        )
        .reset_index()
        .rename(columns={"structure_id": "target_structure_id"})
    )

    summary.insert(0, "source_acronym", source_acronym)
    summary.insert(1, "source_structure_id", int(source_structure_id))
    summary.insert(2, "n_units_sampled", int(n_units_sampled))

    insert_pos = 3
    for k, v in match_info.items():
        summary.insert(insert_pos, k, v)
        insert_pos += 1

    summary.insert(insert_pos, "n_injection_experiments", len(experiment_ids))

    summary = summary.sort_values(
        ["mean_projection_density", "mean_projection_energy"],
        ascending=False,
    )

    return summary.head(top_n_targets).copy()


# =============================================================================
# Diagnostics
# =============================================================================

def write_visual_experiment_diagnostics(
    mcc: MouseConnectivityCache,
    structure_tree,
    output_dir: Path,
):
    """
    Write a diagnostic table showing exact experiment counts for common
    visual areas under cre=False/True/all.
    """
    visual_acronyms = [
        "VISp", "VISl", "VISal", "VISrl", "VISam", "VISpm",
        "VISpor", "VISli", "VISpl", "VISa",
        "LGd", "LP", "NOT", "APN", "SCig",
    ]

    rows = []

    for ac in visual_acronyms:
        try:
            s = structure_tree.get_structures_by_acronym([ac])[0]
        except Exception:
            continue

        sid = int(s["id"])

        for cre_value, cre_label in [
            (False, "non_cre"),
            (True, "cre"),
            (None, "all"),
        ]:
            try:
                exps = get_experiments_safe(
                    mcc=mcc,
                    cre=cre_value,
                    injection_structure_ids=[sid],
                )
                n = len(exps)
            except Exception:
                n = np.nan

            rows.append({
                "acronym": ac,
                "structure_id": sid,
                "structure_name": s.get("name", ""),
                "cre_filter": cre_label,
                "n_exact_injection_experiments": n,
            })

    diag = pd.DataFrame(rows)
    diag.to_csv(output_dir / "visual_exact_injection_experiment_counts.csv", index=False)

    print("\nVisual exact-injection diagnostics:")
    print(diag.to_string(index=False))


# =============================================================================
# Main linking function
# =============================================================================

def run_linking(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    broad_source_acronyms = comma_set(args.exclude_broad_sources)
    exclude_target_acronyms = comma_set(args.exclude_targets)

    sampled, units_with_channels = load_neuropixels_sampled_structures(
        ecephys_manifest=args.ecephys_manifest,
        session_id=args.session_id,
        probe_id=args.probe_id,
        valid_units_only=not args.include_invalid_units,
        min_units_per_structure=args.min_units_per_structure,
        debug_tables=args.debug_tables,
    )

    if broad_source_acronyms:
        sampled = sampled[
            ~sampled["source_acronym"].isin(broad_source_acronyms)
        ].copy()

    sampled_path = output_dir / "neuropixels_sampled_structures.csv"
    units_path = output_dir / "neuropixels_units_with_peak_channel_ccf.csv"

    sampled.to_csv(sampled_path, index=False)
    units_with_channels.to_csv(units_path, index=False)

    print("\nSampled structures after source filtering:")
    if sampled.empty:
        print("[WARN] No sampled structures remain after filtering.")
    else:
        print(
            sampled[
                ["source_acronym", "source_structure_id", "n_units"]
            ].to_string(index=False)
        )

    print("\nLoading Mouse Connectivity Atlas cache...")
    mcc = MouseConnectivityCache(
        resolution=args.resolution,
        manifest_file=args.connectivity_manifest,
    )
    structure_tree = mcc.get_structure_tree()

    if args.write_visual_diagnostics:
        write_visual_experiment_diagnostics(
            mcc=mcc,
            structure_tree=structure_tree,
            output_dir=output_dir,
        )

    all_summaries = []
    match_rows = []

    for _, row in sampled.iterrows():
        source_acronym = str(row["source_acronym"])
        source_structure_id = row["source_structure_id"]

        if pd.isna(source_structure_id):
            continue

        source_structure_id = int(source_structure_id)
        n_units = int(row["n_units"])

        print(f"\nFinding connectivity for {source_acronym} ({source_structure_id})...")

        experiments, match_info = find_experiments_for_source(
            mcc=mcc,
            structure_tree=structure_tree,
            source_structure_id=source_structure_id,
            source_acronym=source_acronym,
            cre=args.cre,
            allow_acronym_search=args.allow_acronym_search,
            allow_descendant_search=args.allow_descendant_search,
            allow_ancestor_fallback=args.allow_ancestor_fallback,
            max_ancestor_steps=args.max_ancestor_steps,
            broad_acronyms=broad_source_acronyms,
        )

        print(
            f"  match_quality={match_info['match_quality']}; "
            f"matched={match_info['matched_injection_acronym']}; "
            f"n_experiments={len(experiments)}"
        )

        match_rows.append({
            "source_acronym": source_acronym,
            "source_structure_id": source_structure_id,
            "n_units_sampled": n_units,
            **match_info,
            "n_injection_experiments": len(experiments),
        })

        summary = summarize_projection_targets(
            mcc=mcc,
            structure_tree=structure_tree,
            experiments=experiments,
            source_acronym=source_acronym,
            source_structure_id=source_structure_id,
            n_units_sampled=n_units,
            match_info=match_info,
            top_n_targets=args.top_n_targets,
            min_projection_density=args.min_projection_density,
            include_descendants_for_targets=args.include_descendant_targets,
            hemisphere_ids=None,
            exclude_target_acronyms=exclude_target_acronyms,
        )

        if not summary.empty:
            all_summaries.append(summary)

    match_df = pd.DataFrame(match_rows)
    match_path = output_dir / "connectivity_match_report.csv"
    match_df.to_csv(match_path, index=False)

    if all_summaries:
        linked = pd.concat(all_summaries, ignore_index=True)
    else:
        linked = pd.DataFrame()

    linked_path = output_dir / "neuropixels_structure_to_connectivity_targets_nextgen.csv"
    linked.to_csv(linked_path, index=False)

    print("\nSaved:")
    print(f"  {sampled_path}")
    print(f"  {units_path}")
    print(f"  {match_path}")
    print(f"  {linked_path}")

    if not match_df.empty:
        print("\nMatch report:")
        print(match_df.to_string(index=False))

    if not linked.empty:
        print("\nTop linked projections:")
        cols = [
            "source_acronym",
            "n_units_sampled",
            "match_quality",
            "matched_injection_acronym",
            "n_injection_experiments",
            "target_acronym",
            "mean_projection_density",
            "mean_projection_energy",
            "mean_normalized_projection_volume",
        ]
        cols = [c for c in cols if c in linked.columns]
        print(linked[cols].head(100).to_string(index=False))
    else:
        print("\nNo linked projection summaries produced.")


# =============================================================================
# CLI
# =============================================================================

def build_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ecephys-manifest", required=True, type=str)
    parser.add_argument("--connectivity-manifest", required=True, type=str)
    parser.add_argument("--session-id", required=True, type=int)
    parser.add_argument("--probe-id", default=None, type=int)
    parser.add_argument("--output-dir", required=True, type=str)

    parser.add_argument("--resolution", default=25, type=int)
    parser.add_argument("--cre", default=None, type=parse_cre_arg)

    parser.add_argument("--include-invalid-units", action="store_true")
    parser.add_argument("--min-units-per-structure", default=3, type=int)
    parser.add_argument("--top-n-targets", default=30, type=int)
    parser.add_argument("--min-projection-density", default=0.0, type=float)

    parser.add_argument(
        "--allow-acronym-search",
        action="store_true",
        help="Search all experiment metadata for source acronym/name if exact ID fails.",
    )

    parser.add_argument(
        "--allow-descendant-search",
        action="store_true",
        help="Use injections in descendant structures if exact ID fails.",
    )

    parser.add_argument(
        "--allow-ancestor-fallback",
        action="store_true",
        help="Use ancestor structures if all other matching fails. Dangerous; marked explicitly.",
    )

    parser.add_argument(
        "--max-ancestor-steps",
        default=2,
        type=int,
        help="Maximum number of ancestor levels to climb if ancestor fallback is allowed.",
    )

    parser.add_argument(
        "--include-descendant-targets",
        action="store_true",
        help="Unionize target summaries include descendant structures.",
    )

    parser.add_argument(
        "--exclude-broad-sources",
        default="grey,Isocortex,CTX,CH,MB,HPF,root",
        type=str,
        help="Comma-separated source acronyms to drop before connectivity matching.",
    )

    parser.add_argument(
        "--exclude-targets",
        default="grey,Isocortex,CTX,CH,MB,HPF,root,fiber tracts,alv,dhc,hc,fx,fxs,df,cc",
        type=str,
        help="Comma-separated target acronyms to remove from projection summaries.",
    )

    parser.add_argument(
        "--write-visual-diagnostics",
        action="store_true",
        help="Write exact injection experiment counts for common visual structures.",
    )

    parser.add_argument(
        "--debug-tables",
        action="store_true",
        help="Print AllenSDK table columns and heads for debugging.",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    run_linking(args)


if __name__ == "__main__":
    main()

'''
python link_allen_np_to_connectivity_nextgen.py \
  --ecephys-manifest /media/maria/notsudata/AllenNeuropixels/manifest.json \
  --connectivity-manifest /media/maria/notsudata/AllenMouseConnectivity/manifest.json \
  --session-id 831882777 \
  --output-dir /home/maria/Science/allen_np_connectivity_nextgen \
  --cre all \
  --allow-acronym-search \
  --allow-descendant-search \
  --write-visual-diagnostics \
  --top-n-targets 30
'''