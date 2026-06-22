#!/usr/bin/env python3

import os
import argparse
from pathlib import Path

import pandas as pd

from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)


def get_probe_ids_for_session(session):
    probes = session.probes

    if isinstance(probes, pd.DataFrame):
        if "id" in probes.columns:
            return [int(x) for x in probes["id"].values]
        return [int(x) for x in probes.index.values]

    raise ValueError("Could not infer probe ids from session.probes")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=str,
        default="/media/maria/notsudata/AllenNeuropixels",
        help="Allen Neuropixels cache dir containing manifest.json",
    )

    parser.add_argument(
        "--out-csv",
        type=str,
        default="/media/maria/notsudata/NeuropixelDataProc/natural_scenes_probe_jobs.csv",
    )

    parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

    sessions = cache.get_session_table().copy()

    print("Session table columns:")
    print(list(sessions.columns))

    # Critical filter:
    # Allen Neuropixels has multiple session types/procedures.
    # natural_scenes belongs to brain_observatory_1, not functional_connectivity.
    if "session_type" in sessions.columns:
        print("\nSession type counts:")
        print(sessions["session_type"].value_counts(dropna=False))

        sessions = sessions[
            sessions["session_type"].astype(str).str.contains(
                "brain_observatory", case=False, na=False
            )
        ].copy()

    session_ids = [int(x) for x in sessions.index.values]

    if args.max_sessions is not None:
        session_ids = session_ids[: args.max_sessions]

    rows = []

    for session_i, session_id in enumerate(session_ids, start=1):
        print("=" * 100)
        print(f"Checking session {session_i}/{len(session_ids)}: {session_id}")
        print("=" * 100)

        try:
            session = cache.get_session_data(session_id)

            stim = session.stimulus_presentations

            if "stimulus_name" not in stim.columns:
                print("  No stimulus_name column, skipping.")
                continue

            has_natural_scenes = stim["stimulus_name"].astype(str).str.contains(
                "natural_scenes", case=False, na=False
            ).any()

            if not has_natural_scenes:
                print("  No natural_scenes in stimulus_presentations, skipping.")
                continue

            n_ns = int(
                stim["stimulus_name"].astype(str).str.contains(
                    "natural_scenes", case=False, na=False
                ).sum()
            )

            probe_ids = get_probe_ids_for_session(session)

            print(f"  natural_scenes presentations: {n_ns}")
            print(f"  probes: {probe_ids}")

            for probe_id in probe_ids:
                rows.append(
                    {
                        "session_id": int(session_id),
                        "probe_id": int(probe_id),
                        "session_type": (
                            str(sessions.loc[session_id, "session_type"])
                            if "session_type" in sessions.columns
                            else ""
                        ),
                        "n_natural_scenes_presentations": n_ns,
                    }
                )

            del session

        except Exception as e:
            print(f"  ERROR checking session {session_id}: {e}")

    jobs = pd.DataFrame(rows)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_csv(out_csv, index=False)

    print("\nDONE")
    print(f"Saved {len(jobs)} probe jobs to:")
    print(out_csv)

    if len(jobs) > 0:
        print("\nPreview:")
        print(jobs.head())


if __name__ == "__main__":
    main()

'''
    python make_natural_scenes_probe_jobs.py \
  --output-dir /media/maria/notsudata/AllenNeuropixels \
  --out-csv /media/maria/notsudata/NeuropixelDataProc/natural_scenes_probe_jobs.csv
    '''