#!/usr/bin/env python3

import argparse
import subprocess
from pathlib import Path

import pandas as pd


def output_exists(save_dir: Path, session_id: int, probe_id: int) -> bool:
    npz_path = (
        save_dir
        / f"session_{session_id}"
        / f"probe_{probe_id}_channel_clusters.npz"
    )
    csv_path = (
        save_dir
        / f"session_{session_id}"
        / f"probe_{probe_id}_channel_clusters.csv"
    )
    json_path = (
        save_dir
        / f"session_{session_id}"
        / f"probe_{probe_id}_summary.json"
    )

    return npz_path.exists() and csv_path.exists() and json_path.exists()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--jobs-csv",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--script",
        type=str,
        required=True,
        help="Path to cluster_lfp_channels_natural_scenes.py",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="/media/maria/notsudata/AllenNeuropixels",
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="/media/maria/notsudata/NeuropixelDataProc",
    )

    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--start-at", type=int, default=0)

    parser.add_argument("--max-presentations", type=int, default=100)
    parser.add_argument("--samples-per-presentation", type=int, default=5)
    parser.add_argument("--max-k", type=int, default=12)

    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip probes whose output files already exist.",
    )

    args = parser.parse_args()

    jobs = pd.read_csv(args.jobs_csv)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    jobs = jobs.iloc[args.start_at:]

    if args.max_jobs is not None:
        jobs = jobs.iloc[: args.max_jobs]

    status_rows = []

    status_csv = save_dir / "probe_job_status.csv"

    for local_i, (_, row) in enumerate(jobs.iterrows(), start=1):
        session_id = int(row["session_id"])
        probe_id = int(row["probe_id"])

        print("\n" + "=" * 100)
        print(f"Job {local_i}/{len(jobs)}")
        print(f"Session: {session_id}")
        print(f"Probe:   {probe_id}")
        print("=" * 100)

        if args.skip_existing and output_exists(save_dir, session_id, probe_id):
            print("Output already exists, skipping.")

            status_rows.append(
                {
                    "session_id": session_id,
                    "probe_id": probe_id,
                    "status": "skipped_existing",
                    "returncode": 0,
                }
            )
            pd.DataFrame(status_rows).to_csv(status_csv, index=False)
            continue

        cmd = [
            "python",
            args.script,
            "--output-dir", args.output_dir,
            "--save-dir", args.save_dir,
            "--session-id", str(session_id),
            "--probe-id", str(probe_id),
            "--max-presentations", str(args.max_presentations),
            "--samples-per-presentation", str(args.samples_per_presentation),
            "--max-k", str(args.max_k),
        ]

        print("Running:")
        print(" ".join(cmd))

        result = subprocess.run(cmd)

        if result.returncode == 0:
            status = "done"
            print(f"DONE session {session_id}, probe {probe_id}")
        else:
            status = "failed"
            print(f"FAILED session {session_id}, probe {probe_id}")

        status_rows.append(
            {
                "session_id": session_id,
                "probe_id": probe_id,
                "status": status,
                "returncode": result.returncode,
            }
        )

        pd.DataFrame(status_rows).to_csv(status_csv, index=False)

    print("\nAll requested jobs finished.")
    print(f"Status CSV: {status_csv}")


if __name__ == "__main__":
    main()

'''
python run_all_natural_scenes_probe_jobs.py \
  --jobs-csv /media/maria/notsudata/NeuropixelDataProc/natural_scenes_probe_jobs.csv \
  --script /home/maria/LFPExperiments/experiments/013--ChannelClustering/cluster_lfp_channels_natural_scenes.py \
  --output-dir /media/maria/notsudata/AllenNeuropixels \
  --save-dir /media/maria/notsudata/NeuropixelDataProc \
  --max-presentations 100 \
  --samples-per-presentation 5 \
  --max-k 12 \
  --skip-existing'''