#!/usr/bin/env python3
"""
Summarize dorsal/ventral/parahippocampal Neuropixels probe mixing.

Input
-----
probe_summary_by_channels.csv
or
probe_summary_by_units.csv

Output
------
1. probe_mixing_category_counts.csv
2. probe_mixing_category_counts.png
3. probe_mixing_binary_counts.csv
4. probe_mixing_binary_counts.png

Main question
-------------
How many probes contain both dorsal-stream-candidate and
ventral-stream-candidate recording sites?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def bool_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)

    x = df[col]

    if x.dtype == bool:
        return x.fillna(False)

    return (
        x.astype(str)
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def assign_probe_mixing_category(row: pd.Series) -> str:
    dorsal = bool(row["has_dorsal_visual"])
    ventral = bool(row["has_ventral_visual"])
    para = bool(row["has_parahippocampal_context"])
    thal = bool(row["has_visual_thalamus"])
    orient = bool(row["has_orienting_action_subcortical"])
    shared = bool(row["has_shared_primary_visual"])

    if dorsal and ventral and para:
        return "dorsal + ventral + parahippocampal"
    if dorsal and ventral:
        return "dorsal + ventral"
    if dorsal and para:
        return "dorsal + parahippocampal"
    if ventral and para:
        return "ventral + parahippocampal"
    if shared and dorsal:
        return "VISp/shared + dorsal"
    if shared and ventral:
        return "VISp/shared + ventral"
    if shared and para:
        return "VISp/shared + parahippocampal"
    if dorsal:
        return "dorsal only"
    if ventral:
        return "ventral only"
    if para:
        return "parahippocampal only"
    if thal:
        return "visual thalamus only"
    if orient:
        return "orienting/action only"
    if shared:
        return "VISp/shared only"

    return "other / unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--probe-summary-csv",
        required=True,
        help="Path to probe_summary_by_channels.csv or probe_summary_by_units.csv",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where summary CSVs and plots will be written",
    )
    parser.add_argument(
        "--title-suffix",
        default="channels",
        help="Text for plot titles, e.g. 'channels' or 'units'",
    )
    args = parser.parse_args()

    input_path = Path(args.probe_summary_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    # -------------------------------------------------------------------------
    # Normalize boolean columns.
    # These columns were created by the earlier classification script.
    # -------------------------------------------------------------------------
    for col in [
        "has_dorsal_visual",
        "has_ventral_visual",
        "has_parahippocampal_context",
        "has_visual_thalamus",
        "has_orienting_action_subcortical",
        "has_shared_primary_visual",
        "candidate_dorsal_plus_ventral_visual_probe",
        "candidate_dorsal_plus_parahippocampal_probe",
        "candidate_ventral_plus_parahippocampal_probe",
        "candidate_visual_plus_parahippocampal_probe",
        "candidate_visual_plus_orienting_probe",
        "candidate_multi_system_probe",
    ]:
        df[col] = bool_col(df, col)

    # -------------------------------------------------------------------------
    # Main category assignment.
    # -------------------------------------------------------------------------
    df["probe_mixing_category"] = df.apply(assign_probe_mixing_category, axis=1)

    category_order = [
        "dorsal + ventral + parahippocampal",
        "dorsal + ventral",
        "dorsal + parahippocampal",
        "ventral + parahippocampal",
        "VISp/shared + dorsal",
        "VISp/shared + ventral",
        "VISp/shared + parahippocampal",
        "dorsal only",
        "ventral only",
        "parahippocampal only",
        "VISp/shared only",
        "visual thalamus only",
        "orienting/action only",
        "other / unknown",
    ]

    category_counts = (
        df["probe_mixing_category"]
        .value_counts()
        .reindex(category_order, fill_value=0)
        .reset_index()
    )
    category_counts.columns = ["probe_mixing_category", "n_probes"]

    category_counts = category_counts[category_counts["n_probes"] > 0].copy()

    category_counts_path = output_dir / "probe_mixing_category_counts.csv"
    category_counts.to_csv(category_counts_path, index=False)

    # -------------------------------------------------------------------------
    # Summary booleans for the direct thesis question.
    # -------------------------------------------------------------------------
    binary_summary = pd.DataFrame(
        [
            {
                "question": "dorsal + ventral visual",
                "n_probes": int(df["candidate_dorsal_plus_ventral_visual_probe"].sum()),
            },
            {
                "question": "dorsal + parahippocampal",
                "n_probes": int(df["candidate_dorsal_plus_parahippocampal_probe"].sum()),
            },
            {
                "question": "ventral + parahippocampal",
                "n_probes": int(df["candidate_ventral_plus_parahippocampal_probe"].sum()),
            },
            {
                "question": "any visual + parahippocampal",
                "n_probes": int(df["candidate_visual_plus_parahippocampal_probe"].sum()),
            },
            {
                "question": "any visual + orienting/action",
                "n_probes": int(df["candidate_visual_plus_orienting_probe"].sum()),
            },
            {
                "question": "any multi-system probe",
                "n_probes": int(df["candidate_multi_system_probe"].sum()),
            },
        ]
    )

    binary_summary_path = output_dir / "probe_mixing_binary_counts.csv"
    binary_summary.to_csv(binary_summary_path, index=False)

    # -------------------------------------------------------------------------
    # Print readable summary.
    # -------------------------------------------------------------------------
    n_total = len(df)
    n_dv = int(df["candidate_dorsal_plus_ventral_visual_probe"].sum())
    pct_dv = 100 * n_dv / max(n_total, 1)

    print("=" * 100)
    print("Probe mixing summary")
    print("=" * 100)
    print(f"Input: {input_path}")
    print(f"Total probes/rows: {n_total}")
    print(f"Dorsal + ventral visual probes: {n_dv} / {n_total} ({pct_dv:.2f}%)")
    print()
    print("Category counts:")
    print(category_counts.to_string(index=False))
    print()
    print("Binary counts:")
    print(binary_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # Plot 1: detailed category counts.
    # -------------------------------------------------------------------------
    plt.figure(figsize=(11, 6))
    plot_df = category_counts.sort_values("n_probes", ascending=True)

    plt.barh(plot_df["probe_mixing_category"], plot_df["n_probes"])
    plt.xlabel("Number of probes")
    plt.ylabel("Probe mixing category")
    plt.title(f"Neuropixels probe anatomical mixing summary ({args.title_suffix})")

    for y, x in enumerate(plot_df["n_probes"].values):
        plt.text(x + 0.2, y, str(int(x)), va="center")

    plt.tight_layout()
    detailed_plot_path = output_dir / "probe_mixing_category_counts.png"
    plt.savefig(detailed_plot_path, dpi=180)
    plt.close()

    # -------------------------------------------------------------------------
    # Plot 2: direct binary summary.
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    plot_bin = binary_summary.sort_values("n_probes", ascending=True)

    plt.barh(plot_bin["question"], plot_bin["n_probes"])
    plt.xlabel("Number of probes")
    plt.ylabel("Probe criterion")
    plt.title(f"How many probes mix dorsal/ventral/context systems? ({args.title_suffix})")

    for y, x in enumerate(plot_bin["n_probes"].values):
        plt.text(x + 0.2, y, str(int(x)), va="center")

    plt.tight_layout()
    binary_plot_path = output_dir / "probe_mixing_binary_counts.png"
    plt.savefig(binary_plot_path, dpi=180)
    plt.close()

    # -------------------------------------------------------------------------
    # Also save the original df with category labels.
    # -------------------------------------------------------------------------
    labeled_path = output_dir / "probe_summary_with_mixing_categories.csv"
    df.to_csv(labeled_path, index=False)

    print()
    print("Saved:")
    print(f"  {category_counts_path}")
    print(f"  {binary_summary_path}")
    print(f"  {labeled_path}")
    print(f"  {detailed_plot_path}")
    print(f"  {binary_plot_path}")


if __name__ == "__main__":
    main()

'''
python summarize_probe_dorsal_ventral_mixing.py \
  --probe-summary-csv /home/maria/LFPExperiments/results/allen_np_dorsal_ventral_probe_classification/probe_summary_by_channels.csv \
  --output-dir /home/maria/LFPExperiments/results/allen_np_dorsal_ventral_probe_classification/summary_plots \
  --title-suffix channels

python summarize_probe_dorsal_ventral_mixing.py \
  --probe-summary-csv /home/maria/LFPExperiments/results/allen_np_dorsal_ventral_probe_classification/probe_summary_by_units.csv \
  --output-dir /home/maria/LFPExperiments/results/allen_np_dorsal_ventral_probe_classification/summary_plots_units \
  --title-suffix units
'''