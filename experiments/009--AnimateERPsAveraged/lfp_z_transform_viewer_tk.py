#!/usr/bin/env python3
"""
Tkinter-based z-transform viewer for Allen Neuropixels LFP animate/inanimate ERP outputs.

Why this version exists:
    Matplotlib key events can get swallowed by the GUI backend/focus manager on Linux.
    This version binds keys to the Tk root window instead, and also provides real Tk
    buttons, so navigation does not depend on Matplotlib focus.

Expected per-probe folder structure:

OUTPUT_ROOT/
  session_<SESSION_ID>__probe_<PROBE_ID>__<PROBE_NAME>/
    lfp_natural_scenes_animate_inanimate_erp_maps.npz
    erp_channel_scores.csv
    metadata.json
    DONE.json

Run:
    python lfp_z_transform_viewer_tk.py

Optional:
    python lfp_z_transform_viewer_tk.py --root /path/to/output/root
    python lfp_z_transform_viewer_tk.py --channel 12
    python lfp_z_transform_viewer_tk.py --debug

Keys:
    Right / n / Space      -> next probe
    Left / p / Backspace   -> previous probe
    Up / k                 -> next channel
    Down / j               -> previous channel
    f                      -> next filter
    F                      -> previous filter
    r                      -> reload folders
    q / Escape             -> quit
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk, messagebox
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from scipy import signal


DEFAULT_OUTPUT_ROOT = Path(
    "/media/maria/notsudata/NeuropixelDataProc/"
    "lfp_natural_scenes_animate_inanimate_erp_maps"
)
NPZ_FILENAME = "lfp_natural_scenes_animate_inanimate_erp_maps.npz"


@dataclass
class ZFilter:
    name: str
    b: np.ndarray
    a: np.ndarray
    equation: str
    story: str


def log(msg: str) -> None:
    print(msg, flush=True)


def make_filters() -> list[ZFilter]:
    a_leak = 0.95
    return [
        ZFilter("identity", np.array([1.0]), np.array([1.0]), "H(z) = 1", "No filtering: y[t] = x[t]."),
        ZFilter("one_sample_delay", np.array([0.0, 1.0]), np.array([1.0]), "H(z) = z⁻¹", "One-sample delay: y[t] = x[t-1]. Magnitude is flat; phase changes."),
        ZFilter("first_difference", np.array([1.0, -1.0]), np.array([1.0]), "H(z) = 1 - z⁻¹", "Discrete derivative / high-pass-ish edge detector."),
        ZFilter("second_difference", np.array([1.0, -2.0, 1.0]), np.array([1.0]), "H(z) = 1 - 2z⁻¹ + z⁻²", "Discrete curvature/acceleration detector."),
        ZFilter("moving_average_3", np.ones(3) / 3.0, np.array([1.0]), "H(z) = (1 + z⁻¹ + z⁻²) / 3", "Tiny low-pass smoother."),
        ZFilter("moving_average_9", np.ones(9) / 9.0, np.array([1.0]), "H(z) = (1 + z⁻¹ + ⋯ + z⁻⁸) / 9", "Longer low-pass smoother."),
        ZFilter("leaky_integrator", np.array([1.0]), np.array([1.0, -a_leak]), f"H(z) = 1 / (1 - {a_leak:.2f}z⁻¹)", "Recursive memory filter; emphasizes slow structure."),
        ZFilter("highpass_leaky", np.array([1.0, -1.0]), np.array([1.0, -a_leak]), f"H(z) = (1 - z⁻¹) / (1 - {a_leak:.2f}z⁻¹)", "Difference filter plus recursive memory."),
    ]


FILTERS = make_filters()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


def discover_probe_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.glob("session_*__probe_*") if p.is_dir() and (p / NPZ_FILENAME).exists()])


def load_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def find_array(npz: np.lib.npyio.NpzFile, candidates: list[str]) -> np.ndarray | None:
    for key in candidates:
        if key in npz.files:
            arr = np.asarray(npz[key])
            if arr.size:
                return arr
    return None


def first_matching_key(npz: np.lib.npyio.NpzFile, must_include: list[str], must_not_include: list[str] | None = None) -> str | None:
    must_not_include = must_not_include or []
    for key in npz.files:
        low = key.lower()
        if all(s in low for s in must_include) and not any(s in low for s in must_not_include):
            return key
    return None


def standardize_map_shape(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim > 2:
        arr = np.nanmean(arr, axis=tuple(range(arr.ndim - 2)))
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
    return arr


def infer_maps(npz_path: Path) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
    with np.load(npz_path, allow_pickle=True) as npz:
        keys = list(npz.files)
        anim = find_array(npz, ["animate_avg", "animate_mean", "animate_map", "erp_animate", "lfp_animate_avg"])
        inanim = find_array(npz, ["inanimate_avg", "inanimate_mean", "inanimate_map", "erp_inanimate", "lfp_inanimate_avg"])
        if anim is None:
            key = first_matching_key(npz, ["animate"], ["inanimate", "diff", "difference"])
            anim = np.asarray(npz[key]) if key else None
        if inanim is None:
            key = first_matching_key(npz, ["inanimate"], ["diff", "difference"])
            inanim = np.asarray(npz[key]) if key else None
        time_vec = find_array(npz, ["time", "times", "t", "time_vector"])
    debug = f"npz keys: {', '.join(keys)}"
    return (
        standardize_map_shape(anim) if anim is not None else None,
        standardize_map_shape(inanim) if inanim is not None else None,
        time_vec,
        debug,
    )


def get_time_axis(n_time: int, metadata: dict[str, Any], time_vec: np.ndarray | None) -> tuple[np.ndarray, float]:
    if time_vec is not None:
        tv = np.squeeze(np.asarray(time_vec, dtype=float))
        if tv.ndim == 1 and tv.size == n_time:
            dt = np.nanmedian(np.diff(tv)) if tv.size > 1 else 1.0
            fs = 1.0 / dt if dt and math.isfinite(dt) else safe_float(metadata.get("fs_lfp"), 1250.0)
            return tv, fs
    fs = safe_float(metadata.get("fs_lfp"), 1250.0)
    return np.arange(n_time) / fs, fs


def zfilter(x: np.ndarray, filt: ZFilter) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x0 = np.nan_to_num(x - np.nanmean(x), nan=0.0)
    return signal.lfilter(filt.b, filt.a, x0)


def waveform_metrics(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=0.0)
    return {
        "rms": float(np.sqrt(np.mean(x * x))),
        "energy": float(np.sum(x * x)),
        "abs_mass": float(np.sum(np.abs(x))),
        "peak_abs": float(np.max(np.abs(x))) if x.size else float("nan"),
    }


def pole_zero_text(filt: ZFilter) -> tuple[str, str]:
    zeros = np.roots(filt.b) if len(filt.b) > 1 else np.array([])
    poles = np.roots(filt.a) if len(filt.a) > 1 else np.array([])

    def fmt(vals: np.ndarray) -> str:
        if vals.size == 0:
            return "none"
        return ", ".join([f"{v.real:.3g}{v.imag:+.3g}i" for v in vals[:5]]) + (" …" if vals.size > 5 else "")

    return fmt(zeros), fmt(poles)


class ZTransformTkViewer:
    def __init__(self, root_path: Path, start_channel: int = 0, debug: bool = False):
        self.root_path = root_path
        self.debug = debug
        self.probe_dirs: list[Path] = []
        self.probe_index = 0
        self.channel_index = max(0, start_channel)
        self.filter_index = 0
        self.cache: dict[Path, tuple[dict[str, Any], pd.DataFrame, np.ndarray | None, np.ndarray | None, np.ndarray | None, str]] = {}
        self.redraw_after_id: str | None = None

        log("[startup] creating Tk window")
        self.root = tk.Tk()
        self.root.title("LFP z-transform viewer — Tk stable")
        self.root.geometry("1500x950")

        self.build_ui()
        self.bind_keys()
        self.reload(initial=True)
        self.schedule_draw()

    @property
    def filt(self) -> ZFilter:
        return FILTERS[self.filter_index % len(FILTERS)]

    def build_ui(self) -> None:
        controls = ttk.Frame(self.root)
        controls.pack(side=tk.TOP, fill=tk.X, padx=5, pady=4)

        ttk.Button(controls, text="← Probe", command=lambda: self.step_probe(-1)).pack(side=tk.LEFT)
        ttk.Button(controls, text="Probe →", command=lambda: self.step_probe(1)).pack(side=tk.LEFT)
        ttk.Separator(controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(controls, text="↓ Channel", command=lambda: self.step_channel(-1)).pack(side=tk.LEFT)
        ttk.Button(controls, text="Channel ↑", command=lambda: self.step_channel(1)).pack(side=tk.LEFT)
        ttk.Separator(controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(controls, text="Prev filter", command=lambda: self.step_filter(-1)).pack(side=tk.LEFT)
        ttk.Button(controls, text="Next filter", command=lambda: self.step_filter(1)).pack(side=tk.LEFT)
        ttk.Button(controls, text="Reload", command=lambda: self.reload(initial=False)).pack(side=tk.LEFT, padx=6)
        ttk.Button(controls, text="Quit", command=self.root.destroy).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="starting...")
        ttk.Label(controls, textvariable=self.status_var).pack(side=tk.LEFT, padx=16)

        self.fig = Figure(figsize=(15, 9), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar_frame = ttk.Frame(self.root)
        toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, toolbar_frame)

    def bind_keys(self) -> None:
        # bind_all catches keys even when the matplotlib canvas has focus.
        self.root.bind_all("<Right>", lambda e: self.step_probe(1))
        self.root.bind_all("<Left>", lambda e: self.step_probe(-1))
        self.root.bind_all("<space>", lambda e: self.step_probe(1))
        self.root.bind_all("n", lambda e: self.step_probe(1))
        self.root.bind_all("p", lambda e: self.step_probe(-1))
        self.root.bind_all("<BackSpace>", lambda e: self.step_probe(-1))

        self.root.bind_all("<Up>", lambda e: self.step_channel(1))
        self.root.bind_all("<Down>", lambda e: self.step_channel(-1))
        self.root.bind_all("k", lambda e: self.step_channel(1))
        self.root.bind_all("j", lambda e: self.step_channel(-1))

        self.root.bind_all("f", lambda e: self.step_filter(1))
        self.root.bind_all("F", lambda e: self.step_filter(-1))
        self.root.bind_all("r", lambda e: self.reload(initial=False))
        self.root.bind_all("q", lambda e: self.root.destroy())
        self.root.bind_all("<Escape>", lambda e: self.root.destroy())
        self.root.bind_all("<MouseWheel>", self.on_mousewheel)
        self.root.bind_all("<Button-4>", lambda e: self.step_channel(1))   # Linux wheel up
        self.root.bind_all("<Button-5>", lambda e: self.step_channel(-1))  # Linux wheel down

    def on_mousewheel(self, event) -> None:
        if getattr(event, "delta", 0) > 0:
            self.step_channel(1)
        else:
            self.step_channel(-1)

    def reload(self, initial: bool = False) -> None:
        log(f"[reload] scanning {self.root_path}")
        old = self.probe_dirs[self.probe_index] if self.probe_dirs else None
        self.probe_dirs = discover_probe_dirs(self.root_path)
        self.cache.clear()
        if old in self.probe_dirs:
            self.probe_index = self.probe_dirs.index(old)
        else:
            self.probe_index = min(self.probe_index, max(len(self.probe_dirs) - 1, 0))
        log(f"[reload] found {len(self.probe_dirs)} probe folders")
        if not initial:
            self.schedule_draw()

    def current_probe_dir(self) -> Path | None:
        if not self.probe_dirs:
            return None
        self.probe_index %= len(self.probe_dirs)
        return self.probe_dirs[self.probe_index]

    def load_current_probe(self):
        probe_dir = self.current_probe_dir()
        if probe_dir is None:
            return None
        if probe_dir not in self.cache:
            log(f"[load] {probe_dir.name}")
            metadata = read_json(probe_dir / "metadata.json") | read_json(probe_dir / "DONE.json")
            scores = load_scores(probe_dir / "erp_channel_scores.csv")
            anim_map, inanim_map, time_vec, debug = infer_maps(probe_dir / NPZ_FILENAME)
            self.cache[probe_dir] = (metadata, scores, anim_map, inanim_map, time_vec, debug)
        return probe_dir, *self.cache[probe_dir]

    def schedule_draw(self) -> None:
        # Coalesces repeated keypresses into a single redraw.
        if self.redraw_after_id is not None:
            self.root.after_cancel(self.redraw_after_id)
        self.redraw_after_id = self.root.after(30, self.draw)

    def step_probe(self, delta: int) -> None:
        if self.probe_dirs:
            self.probe_index = (self.probe_index + delta) % len(self.probe_dirs)
        log(f"[key] probe {self.probe_index + 1}/{max(len(self.probe_dirs), 1)}")
        self.schedule_draw()

    def step_channel(self, delta: int) -> None:
        self.channel_index = max(0, self.channel_index + delta)
        log(f"[key] channel {self.channel_index}")
        self.schedule_draw()

    def step_filter(self, delta: int) -> None:
        self.filter_index = (self.filter_index + delta) % len(FILTERS)
        log(f"[key] filter {self.filter_index + 1}/{len(FILTERS)}: {self.filt.name}")
        self.schedule_draw()

    def draw_message(self, message: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.axis("off")
        self.canvas.draw_idle()
        self.status_var.set(message.split("\n")[0])

    def draw(self) -> None:
        self.redraw_after_id = None
        try:
            log("[draw] start")
            loaded = self.load_current_probe()
            if loaded is None:
                self.draw_message(f"No NPZ probe outputs found.\nRoot:\n{self.root_path}")
                return

            probe_dir, metadata, scores, anim_map, inanim_map, time_vec, debug = loaded
            if anim_map is None or inanim_map is None:
                self.draw_message(f"Could not find animate/inanimate arrays in:\n{probe_dir / NPZ_FILENAME}\n\n{debug}")
                return

            n_channels = min(anim_map.shape[0], inanim_map.shape[0])
            n_time = min(anim_map.shape[1], inanim_map.shape[1])
            self.channel_index %= max(n_channels, 1)
            ch = self.channel_index
            animate = anim_map[ch, :n_time]
            inanimate = inanim_map[ch, :n_time]
            diff = animate - inanimate
            t, fs = get_time_axis(n_time, metadata, time_vec)
            if len(t) != n_time:
                t = np.arange(n_time) / fs

            filt = self.filt
            y_anim = zfilter(animate, filt)
            y_inanim = zfilter(inanimate, filt)
            y_diff = y_anim - y_inanim

            self.fig.clear()
            gs = GridSpec(3, 3, figure=self.fig, width_ratios=[1.0, 1.35, 1.35], height_ratios=[1, 1, 1], wspace=0.35, hspace=0.45)

            ax_text = self.fig.add_subplot(gs[:, 0])
            ax_text.axis("off")
            channel_id = "—"
            row_text = ""
            if not scores.empty:
                row = scores.iloc[min(ch, len(scores) - 1)]
                if "channel_id" in row.index:
                    channel_id = row["channel_id"]
                for col in [
                    "difference_coherence_power_score",
                    "difference_rms_score_window",
                    "animate_rms_score_window",
                    "inanimate_rms_score_window",
                    "inanimate_minus_animate_cancellation_index_score",
                ]:
                    if col in row.index:
                        row_text += f"{col}: {safe_float(row[col]):.4g}\n"

            m_anim = waveform_metrics(y_anim)
            m_inanim = waveform_metrics(y_inanim)
            m_diff = waveform_metrics(y_diff)
            zeros_txt, poles_txt = pole_zero_text(filt)

            text = f"""
Z-transform LFP viewer — Tk version

Probe {self.probe_index + 1} / {len(self.probe_dirs)}
folder: {probe_dir.name}
session: {metadata.get('session_id', '?')}
probe:   {metadata.get('probe_name', '?')} / {metadata.get('probe_id', '?')}

Channel {ch + 1} / {n_channels}
channel_id: {channel_id}
fs: {fs:.3f} Hz

Current filter:
{filt.name}
{filt.equation}

{filt.story}

zeros: {zeros_txt}
poles: {poles_txt}

Filtered metrics:
animate RMS:   {m_anim['rms']:.4g}
inanimate RMS: {m_inanim['rms']:.4g}
diff RMS:      {m_diff['rms']:.4g}
diff energy:   {m_diff['energy']:.4g}
diff |mass|:   {m_diff['abs_mass']:.4g}
diff peak |x|: {m_diff['peak_abs']:.4g}

Score row hints:
{row_text if row_text else 'No channel score CSV row found.'}

Keys:
←/p previous probe | →/n/space next probe
↓/j prev channel | ↑/k next channel
f next filter | F previous filter
r reload | q/Esc quit
"""
            ax_text.text(0.02, 0.98, text, ha="left", va="top", family="monospace", fontsize=8.0, transform=ax_text.transAxes)

            ax = self.fig.add_subplot(gs[0, 1])
            ax.plot(t, animate, label="animate avg")
            ax.plot(t, inanimate, label="inanimate avg", alpha=0.8)
            ax.set_title("Raw condition averages")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("LFP")
            ax.legend(fontsize=8)

            ax = self.fig.add_subplot(gs[0, 2])
            ax.plot(t, diff)
            ax.axhline(0, linewidth=0.8)
            ax.set_title("Raw animate - inanimate")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Δ LFP")

            ax = self.fig.add_subplot(gs[1, 1])
            ax.plot(t, y_anim, label="H(z) animate")
            ax.plot(t, y_inanim, label="H(z) inanimate", alpha=0.8)
            ax.set_title("After z-domain filter")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("filtered LFP")
            ax.legend(fontsize=8)

            ax = self.fig.add_subplot(gs[1, 2])
            ax.plot(t, y_diff)
            ax.axhline(0, linewidth=0.8)
            ax.set_title("Filtered animate - inanimate")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("filtered Δ")

            ax = self.fig.add_subplot(gs[2, 1])
            w, h = signal.freqz(filt.b, filt.a, worN=1024, fs=fs)
            ax.plot(w, np.abs(h))
            ax.set_title("Frequency response |H(e^{iω})|")
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("gain")
            ax.set_xlim(0, fs / 2)

            ax = self.fig.add_subplot(gs[2, 2])
            theta = np.linspace(0, 2 * np.pi, 512)
            ax.plot(np.cos(theta), np.sin(theta), linestyle="--", linewidth=1)
            zeros = np.roots(filt.b) if len(filt.b) > 1 else np.array([])
            poles = np.roots(filt.a) if len(filt.a) > 1 else np.array([])
            if zeros.size:
                ax.scatter(zeros.real, zeros.imag, marker="o", s=70, label="zeros")
            if poles.size:
                ax.scatter(poles.real, poles.imag, marker="x", s=80, label="poles")
            if zeros.size or poles.size:
                ax.legend(fontsize=8, loc="best")
            ax.axhline(0, linewidth=0.8)
            ax.axvline(0, linewidth=0.8)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title("Pole-zero view in z-plane")
            ax.set_xlabel("Re(z)")
            ax.set_ylabel("Im(z)")
            ax.set_xlim(-1.4, 1.4)
            ax.set_ylim(-1.4, 1.4)

            self.fig.suptitle(f"{probe_dir.name} | channel {ch} | {filt.equation}", fontsize=12)
            self.canvas.draw_idle()
            self.status_var.set(f"Probe {self.probe_index + 1}/{len(self.probe_dirs)} | channel {ch + 1}/{n_channels} | {filt.equation}")
            log("[draw] done")
        except Exception as e:
            log(f"[ERROR] {type(e).__name__}: {e}")
            messagebox.showerror("Z-transform viewer error", f"{type(e).__name__}: {e}")
            raise

    def run(self) -> None:
        log("[mainloop] starting Tk event loop")
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tkinter z-transform GUI for LFP animate/inanimate ERP maps.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT, help=f"ERP output root. Default: {DEFAULT_OUTPUT_ROOT}")
    parser.add_argument("--channel", type=int, default=0, help="Starting channel index, zero-based.")
    parser.add_argument("--debug", action="store_true", help="Print extra stage information.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log(f"[args] root={args.root}")
    viewer = ZTransformTkViewer(root_path=args.root, start_channel=args.channel, debug=args.debug)
    viewer.run()


if __name__ == "__main__":
    main()
