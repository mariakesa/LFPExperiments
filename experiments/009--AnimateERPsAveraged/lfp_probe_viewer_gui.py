#!/usr/bin/env python3
"""
GUI viewer for Allen Neuropixels LFP animate/inanimate ERP + interference outputs.

Each frame/page shows one processed session/probe folder from the ERP/interference
pipeline. Navigate with keyboard arrows:

    Right / Down / Space / n  -> next probe
    Left / Up / Backspace / p -> previous probe
    Home                      -> first probe
    End                       -> last probe
    r                         -> reload output folders
    q / Escape                -> quit

Expected per-probe folder structure:

OUTPUT_ROOT/
  session_<SESSION_ID>__probe_<PROBE_ID>__<PROBE_NAME>/
    lfp_natural_scenes_animate_inanimate_erp_maps.npz
    erp_channel_scores.csv
    metadata.json
    quicklook_animate_map.png
    quicklook_inanimate_map.png
    quicklook_difference_map.png
    quicklook_mean_waveforms.png
    DONE.json

Run:
    python lfp_probe_viewer_gui.py

Optional:
    python lfp_probe_viewer_gui.py --root /path/to/output/root
    python lfp_probe_viewer_gui.py --sort difference_coherence_power_score
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec


DEFAULT_OUTPUT_ROOT = Path(
    "/media/maria/notsudata/NeuropixelDataProc/"
    "lfp_natural_scenes_animate_inanimate_erp_maps"
)

DEFAULT_SORT_COLUMNS = [
    "difference_coherence_power_score",
    "inanimate_minus_animate_cancellation_index_score",
    "difference_pairwise_cosine_score",
    "difference_spectral_coherence_score_theta_4_8_mean",
    "difference_rms_score_window",
]

QUICKLOOK_FILES = [
    ("Animate ERP", "quicklook_animate_map.png"),
    ("Inanimate ERP", "quicklook_inanimate_map.png"),
    ("Animate - Inanimate", "quicklook_difference_map.png"),
    ("Mean waveforms", "quicklook_mean_waveforms.png"),
]


# -----------------------------------------------------------------------------
# Loading helpers
# -----------------------------------------------------------------------------

def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def load_channel_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def choose_sort_column(df: pd.DataFrame, requested: str | None) -> str | None:
    if df.empty:
        return None
    if requested and requested in df.columns:
        return requested
    for col in DEFAULT_SORT_COLUMNS:
        if col in df.columns:
            return col
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    return numeric_cols[0] if numeric_cols else None


def best_row(df: pd.DataFrame, requested_sort_col: str | None) -> tuple[pd.Series | None, str | None]:
    if df.empty:
        return None, None
    sort_col = choose_sort_column(df, requested_sort_col)
    if sort_col is None:
        return df.iloc[0], None
    ranked = df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    return ranked.iloc[0], sort_col


def discover_probe_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    candidates = []
    for p in sorted(root.glob("session_*__probe_*")):
        if not p.is_dir():
            continue
        has_scores = (p / "erp_channel_scores.csv").exists()
        has_npz = (p / "lfp_natural_scenes_animate_inanimate_erp_maps.npz").exists()
        has_done = (p / "DONE.json").exists()
        if has_scores or has_npz or has_done:
            candidates.append(p)
    return candidates


def summarize_probe_dir(probe_dir: Path, sort_col: str | None) -> dict[str, Any]:
    metadata = read_json(probe_dir / "metadata.json")
    done = read_json(probe_dir / "DONE.json")
    scores = load_channel_scores(probe_dir / "erp_channel_scores.csv")
    row, actual_sort_col = best_row(scores, sort_col)

    summary: dict[str, Any] = {
        "probe_dir": probe_dir,
        "metadata": metadata,
        "done": done,
        "scores": scores,
        "best_row": row,
        "sort_col": actual_sort_col,
    }

    # Try metadata first, then parse from folder name as fallback.
    summary["session_id"] = metadata.get("session_id", done.get("session_id", "?"))
    summary["probe_id"] = metadata.get("probe_id", done.get("probe_id", "?"))
    summary["probe_name"] = metadata.get("probe_name", done.get("probe_name", probe_dir.name))
    summary["n_presentations"] = metadata.get("n_presentations", "?")
    summary["n_channels"] = metadata.get("n_channels", "?")
    summary["n_animate"] = metadata.get("n_animate", "?")
    summary["n_inanimate"] = metadata.get("n_inanimate", "?")
    summary["fs_lfp"] = metadata.get("fs_lfp", "?")
    return summary


def sort_probe_dirs(probe_dirs: list[Path], sort_col: str | None, descending: bool = True) -> list[Path]:
    """Sort folders globally by their best channel's chosen metric, when available."""
    scored = []
    for p in probe_dirs:
        df = load_channel_scores(p / "erp_channel_scores.csv")
        row, actual_col = best_row(df, sort_col)
        value = float("-inf")
        if row is not None:
            col = actual_col or sort_col
            if col and col in row.index:
                value = safe_float(row[col], float("-inf"))
        scored.append((value, str(p), p))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=descending)
    return [p for _, _, p in scored]


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

def add_missing_image_message(ax: plt.Axes, title: str, path: Path) -> None:
    ax.set_title(title, fontsize=10)
    ax.text(
        0.5,
        0.5,
        f"Missing image\n{path.name}",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def show_image(ax: plt.Axes, title: str, path: Path) -> None:
    if not path.exists():
        add_missing_image_message(ax, title, path)
        return
    try:
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    except Exception as e:
        ax.set_title(title, fontsize=10)
        ax.text(
            0.5,
            0.5,
            f"Could not load image\n{path.name}\n{type(e).__name__}: {e}",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])


def format_metric(row: pd.Series | None, col: str, label: str | None = None, digits: int = 4) -> str:
    label = label or col
    if row is None or col not in row.index:
        return f"{label}: —"
    val = row[col]
    if isinstance(val, (int, np.integer)):
        return f"{label}: {int(val)}"
    f = safe_float(val)
    if math.isnan(f):
        return f"{label}: {val}"
    return f"{label}: {f:.{digits}g}"


def build_text_panel(summary: dict[str, Any], page_idx: int, n_pages: int) -> str:
    row = summary.get("best_row")
    sort_col = summary.get("sort_col")
    probe_dir: Path = summary["probe_dir"]

    lines = []
    lines.append(f"Probe frame {page_idx + 1} / {n_pages}")
    lines.append("")
    lines.append(f"session_id: {summary.get('session_id')}")
    lines.append(f"probe:      {summary.get('probe_name')} / {summary.get('probe_id')}")
    lines.append(f"folder:     {probe_dir.name}")
    lines.append("")
    lines.append(f"presentations: {summary.get('n_presentations')}")
    lines.append(f"animate / inanimate: {summary.get('n_animate')} / {summary.get('n_inanimate')}")
    lines.append(f"channels: {summary.get('n_channels')}")
    lines.append(f"fs_lfp: {summary.get('fs_lfp')}")
    lines.append("")

    if row is None:
        lines.append("No erp_channel_scores.csv loaded.")
    else:
        lines.append("Best channel according to current ranking:")
        if sort_col:
            lines.append(f"ranking column: {sort_col}")
        lines.append(format_metric(row, "channel_index", "channel_index", digits=0))
        lines.append(format_metric(row, "channel_id", "channel_id", digits=0))
        lines.append("")
        lines.append("Constructive / destructive interference:")
        lines.append(format_metric(row, "difference_coherence_power_score", "Δ coherence power"))
        lines.append(format_metric(row, "animate_coherence_power_score", "animate coherence"))
        lines.append(format_metric(row, "inanimate_coherence_power_score", "inanimate coherence"))
        lines.append(format_metric(row, "inanimate_minus_animate_cancellation_index_score", "inanim - anim cancellation"))
        lines.append(format_metric(row, "difference_pairwise_cosine_score", "Δ pairwise cosine"))
        lines.append("")
        lines.append("ERP amplitude scores:")
        lines.append(format_metric(row, "difference_rms_score_window", "Δ RMS"))
        lines.append(format_metric(row, "animate_rms_score_window", "animate RMS"))
        lines.append(format_metric(row, "inanimate_rms_score_window", "inanimate RMS"))
        lines.append("")
        lines.append("Frequency / PLV hints:")
        candidate_cols = [
            "difference_spectral_coherence_score_delta_1_4_mean",
            "difference_spectral_coherence_score_theta_4_8_mean",
            "difference_spectral_coherence_score_alpha_8_12_mean",
            "difference_spectral_coherence_score_beta_13_30_mean",
            "difference_spectral_coherence_score_low_gamma_30_40_mean",
            "difference_plv_score_by_band_delta_1_4",
            "difference_plv_score_by_band_theta_4_8",
            "difference_plv_score_by_band_alpha_8_12",
            "difference_plv_score_by_band_beta_13_30",
            "difference_plv_score_by_band_low_gamma_30_40",
        ]
        shown = 0
        for col in candidate_cols:
            if col in row.index:
                lines.append(format_metric(row, col, col.replace("difference_", "Δ ")))
                shown += 1
        if shown == 0:
            lines.append("No spectral/PLV columns found yet.")

    lines.append("")
    lines.append("Keys: ←/p previous | →/space/n next | Home/End | r reload | q/Esc quit")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# GUI class
# -----------------------------------------------------------------------------

class ProbeViewer:
    def __init__(self, root: Path, sort_col: str | None, descending: bool = True):
        self.root = root
        self.sort_col = sort_col
        self.descending = descending
        self.probe_dirs: list[Path] = []
        self.index = 0
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.canvas.manager.set_window_title("LFP animate/inanimate probe viewer")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.reload(keep_current=False)

    def reload(self, keep_current: bool = True) -> None:
        old_dir = self.probe_dirs[self.index] if keep_current and self.probe_dirs else None
        dirs = discover_probe_dirs(self.root)
        dirs = sort_probe_dirs(dirs, self.sort_col, descending=self.descending)
        self.probe_dirs = dirs
        if old_dir in self.probe_dirs:
            self.index = self.probe_dirs.index(old_dir)
        else:
            self.index = min(self.index, max(len(self.probe_dirs) - 1, 0))
        self.draw()

    def draw(self) -> None:
        self.fig.clear()
        if not self.probe_dirs:
            ax = self.fig.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                f"No processed probe folders found.\nRoot:\n{self.root}",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=14,
            )
            ax.axis("off")
            self.fig.tight_layout()
            self.fig.canvas.draw_idle()
            return

        probe_dir = self.probe_dirs[self.index]
        summary = summarize_probe_dir(probe_dir, self.sort_col)

        gs = GridSpec(
            3,
            3,
            figure=self.fig,
            width_ratios=[1.1, 1.4, 1.4],
            height_ratios=[1.0, 1.0, 0.9],
            wspace=0.20,
            hspace=0.28,
        )

        ax_text = self.fig.add_subplot(gs[:, 0])
        ax_text.axis("off")
        ax_text.text(
            0.02,
            0.98,
            build_text_panel(summary, self.index, len(self.probe_dirs)),
            ha="left",
            va="top",
            family="monospace",
            fontsize=8.7,
            transform=ax_text.transAxes,
        )

        image_axes = [
            self.fig.add_subplot(gs[0, 1]),
            self.fig.add_subplot(gs[0, 2]),
            self.fig.add_subplot(gs[1, 1]),
            self.fig.add_subplot(gs[1, 2]),
        ]
        for ax, (title, filename) in zip(image_axes, QUICKLOOK_FILES):
            show_image(ax, title, probe_dir / filename)

        # Bottom-right-ish table: show top channels for current sort column.
        ax_table = self.fig.add_subplot(gs[2, 1:])
        ax_table.axis("off")
        scores: pd.DataFrame = summary.get("scores", pd.DataFrame())
        sort_col = summary.get("sort_col")
        if scores.empty:
            ax_table.text(0.5, 0.5, "No channel score table found.", ha="center", va="center")
        else:
            cols = [
                "channel_index",
                "channel_id",
                sort_col,
                "difference_coherence_power_score",
                "inanimate_minus_animate_cancellation_index_score",
                "difference_pairwise_cosine_score",
                "difference_rms_score_window",
            ]
            cols = [] if sort_col is None else cols
            if sort_col is None:
                cols = ["channel_index", "channel_id"]
            cols = [c for i, c in enumerate(cols) if c and c in scores.columns and c not in cols[:i]]
            if not cols:
                cols = list(scores.columns[:6])
            view = scores.copy()
            if sort_col and sort_col in view.columns:
                view = view.sort_values(sort_col, ascending=False)
            view = view[cols].head(8).copy()
            for c in view.columns:
                if pd.api.types.is_numeric_dtype(view[c]):
                    view[c] = view[c].map(lambda x: f"{x:.4g}" if pd.notna(x) else "")
            table = ax_table.table(
                cellText=view.values,
                colLabels=view.columns,
                loc="center",
                cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(7.5)
            table.scale(1, 1.35)
            ax_table.set_title("Top channels", fontsize=10)

        title = (
            f"{summary.get('probe_name')} | session {summary.get('session_id')} | "
            f"probe {summary.get('probe_id')}"
        )
        self.fig.suptitle(title, fontsize=13)
        self.fig.tight_layout(rect=[0, 0.02, 1, 0.96])
        self.fig.canvas.draw_idle()

    def step(self, delta: int) -> None:
        if not self.probe_dirs:
            return
        self.index = (self.index + delta) % len(self.probe_dirs)
        self.draw()

    def on_key(self, event) -> None:
        key = event.key
        if key in {"right", "down", " ", "space", "n"}:
            self.step(1)
        elif key in {"left", "up", "backspace", "p"}:
            self.step(-1)
        elif key == "home":
            self.index = 0
            self.draw()
        elif key == "end":
            if self.probe_dirs:
                self.index = len(self.probe_dirs) - 1
            self.draw()
        elif key == "r":
            self.reload(keep_current=True)
        elif key in {"escape", "q"}:
            plt.close(self.fig)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flip-through GUI for LFP animate/inanimate ERP/interference probe outputs."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output root from the ERP pipeline. Default: {DEFAULT_OUTPUT_ROOT}",
    )
    parser.add_argument(
        "--sort",
        type=str,
        default="difference_coherence_power_score",
        help=(
            "Metric used to sort probes globally and rank channels inside each probe. "
            "Use a column from erp_channel_scores.csv."
        ),
    )
    parser.add_argument(
        "--ascending",
        action="store_true",
        help="Sort ascending instead of descending.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    viewer = ProbeViewer(
        root=args.root,
        sort_col=args.sort,
        descending=not args.ascending,
    )
    plt.show()


if __name__ == "__main__":
    main()
