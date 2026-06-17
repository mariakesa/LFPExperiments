#!/usr/bin/env python3
"""
Z-transform GUI viewer for Allen Neuropixels LFP animate/inanimate ERP outputs.

This is meant as a companion to the flip-through probe GUI. Each frame shows one
processed session/probe folder and lets you inspect simple z-domain filters as
"machines that mix delayed copies" of the animate/inanimate average LFP.

Expected per-probe folder structure, same as the ERP/interference GUI:

OUTPUT_ROOT/
  session_<SESSION_ID>__probe_<PROBE_ID>__<PROBE_NAME>/
    lfp_natural_scenes_animate_inanimate_erp_maps.npz
    erp_channel_scores.csv
    metadata.json
    DONE.json

Run:
    python lfp_z_transform_viewer_gui.py

Optional:
    python lfp_z_transform_viewer_gui.py --root /path/to/output/root
    python lfp_z_transform_viewer_gui.py --channel 12

Keys:
    Right / n / Space      -> next probe
    Left / p / Backspace   -> previous probe
    Up / k                 -> next channel
    Down / j               -> previous channel
    f                      -> next filter
    F                      -> previous filter
    r                      -> reload folders
    q / Escape             -> quit

Filters included:
    identity                 H(z) = 1
    one_sample_delay         H(z) = z^-1
    first_difference         H(z) = 1 - z^-1
    second_difference        H(z) = 1 - 2z^-1 + z^-2
    moving_average_3         H(z) = (1 + z^-1 + z^-2) / 3
    moving_average_9         H(z) = sum_{k=0}^{8} z^-k / 9
    leaky_integrator         H(z) = 1 / (1 - a z^-1), a=0.95
    highpass_leaky           H(z) = (1 - z^-1) / (1 - a z^-1), a=0.95
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import signal

# Matplotlib has default key bindings for arrows/home/etc. Disable the ones
# that commonly steal focus from small custom viewers.
plt.rcParams["keymap.back"] = []
plt.rcParams["keymap.forward"] = []
plt.rcParams["keymap.home"] = []
plt.rcParams["keymap.save"] = []
plt.rcParams["keymap.quit"] = []
plt.rcParams["keymap.quit_all"] = []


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


def make_filters() -> list[ZFilter]:
    a_leak = 0.95
    return [
        ZFilter(
            name="identity",
            b=np.array([1.0]),
            a=np.array([1.0]),
            equation="H(z) = 1",
            story="No filtering. The output is the input: y[t] = x[t].",
        ),
        ZFilter(
            name="one_sample_delay",
            b=np.array([0.0, 1.0]),
            a=np.array([1.0]),
            equation="H(z) = z⁻¹",
            story="A one-sample delay: y[t] = x[t-1].",
        ),
        ZFilter(
            name="first_difference",
            b=np.array([1.0, -1.0]),
            a=np.array([1.0]),
            equation="H(z) = 1 - z⁻¹",
            story="Discrete derivative / high-pass-ish edge detector: y[t] = x[t] - x[t-1].",
        ),
        ZFilter(
            name="second_difference",
            b=np.array([1.0, -2.0, 1.0]),
            a=np.array([1.0]),
            equation="H(z) = 1 - 2z⁻¹ + z⁻²",
            story="Discrete curvature/acceleration detector: y[t] = x[t] - 2x[t-1] + x[t-2].",
        ),
        ZFilter(
            name="moving_average_3",
            b=np.ones(3) / 3.0,
            a=np.array([1.0]),
            equation="H(z) = (1 + z⁻¹ + z⁻²) / 3",
            story="Tiny low-pass smoother: average the current sample and two delayed copies.",
        ),
        ZFilter(
            name="moving_average_9",
            b=np.ones(9) / 9.0,
            a=np.array([1.0]),
            equation="H(z) = (1 + z⁻¹ + ⋯ + z⁻⁸) / 9",
            story="Longer low-pass smoother: average nine neighboring delayed copies.",
        ),
        ZFilter(
            name="leaky_integrator",
            b=np.array([1.0]),
            a=np.array([1.0, -a_leak]),
            equation=f"H(z) = 1 / (1 - {a_leak:.2f}z⁻¹)",
            story="Recursive memory filter: y[t] = x[t] + a y[t-1]. Strongly emphasizes slow structure.",
        ),
        ZFilter(
            name="highpass_leaky",
            b=np.array([1.0, -1.0]),
            a=np.array([1.0, -a_leak]),
            equation=f"H(z) = (1 - z⁻¹) / (1 - {a_leak:.2f}z⁻¹)",
            story="Difference filter plus recursive memory. Useful for sharp transients with some temporal context.",
        ),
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
    out = []
    for p in sorted(root.glob("session_*__probe_*")):
        if p.is_dir() and (p / NPZ_FILENAME).exists():
            out.append(p)
    return out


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


def infer_maps(npz_path: Path) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
    """Return animate_map, inanimate_map, time_vector, debug_text.

    Maps should end as shape (channels, time). This function is intentionally
    forgiving because pipeline key names can drift while the goblins are coding.
    """
    with np.load(npz_path, allow_pickle=True) as npz:
        keys = list(npz.files)
        anim = find_array(npz, [
            "animate_avg", "animate_mean", "animate_map", "erp_animate", "lfp_animate_avg",
        ])
        inanim = find_array(npz, [
            "inanimate_avg", "inanimate_mean", "inanimate_map", "erp_inanimate", "lfp_inanimate_avg",
        ])

        if anim is None:
            key = first_matching_key(npz, ["animate"], ["inanimate", "diff", "difference"])
            anim = np.asarray(npz[key]) if key else None
        if inanim is None:
            key = first_matching_key(npz, ["inanimate"], ["diff", "difference"])
            inanim = np.asarray(npz[key]) if key else None

        time_vec = find_array(npz, ["time", "times", "t", "time_vector"])

    debug = f"npz keys: {', '.join(keys)}"
    anim = standardize_map_shape(anim) if anim is not None else None
    inanim = standardize_map_shape(inanim) if inanim is not None else None
    return anim, inanim, time_vec, debug


def standardize_map_shape(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim > 2:
        # Collapse leading dimensions except the last two if a trial dimension survived.
        arr = np.nanmean(arr, axis=tuple(range(arr.ndim - 2)))
    # Heuristic: channels are usually fewer than time samples.
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
    return arr


def get_time_axis(n_time: int, metadata: dict[str, Any], time_vec: np.ndarray | None) -> tuple[np.ndarray, float]:
    if time_vec is not None:
        tv = np.squeeze(np.asarray(time_vec, dtype=float))
        if tv.ndim == 1 and tv.size == n_time:
            dt = np.nanmedian(np.diff(tv)) if tv.size > 1 else 1.0
            fs = 1.0 / dt if dt and math.isfinite(dt) else safe_float(metadata.get("fs_lfp"), 1.0)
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
    """Return short human-readable zero and pole lists.

    The GUI text panel expects two separate strings:
        zeros_txt, poles_txt = pole_zero_text(filt)
    """
    zeros = np.roots(filt.b) if len(filt.b) > 1 else np.array([])
    poles = np.roots(filt.a) if len(filt.a) > 1 else np.array([])

    def fmt(vals: np.ndarray) -> str:
        if vals.size == 0:
            return "none"
        chunks = []
        for v in vals[:5]:
            chunks.append(f"{v.real:.3g}{v.imag:+.3g}i")
        if vals.size > 5:
            chunks.append("…")
        return ", ".join(chunks)

    return fmt(zeros), fmt(poles)



class ZTransformViewer:
    """Stable keyboard-first z-transform viewer.

    This version deliberately avoids Matplotlib Button widgets and tight_layout.
    On some Linux backends those two together can steal keyboard focus or make the
    canvas feel frozen after a few redraws. Navigation is keyboard + mouse wheel.
    """

    def __init__(self, root: Path, start_channel: int, debug_keys: bool = False):
        self.root = root
        self.probe_dirs = discover_probe_dirs(root)
        self.probe_index = 0
        self.channel_index = max(0, start_channel)
        self.filter_index = 0
        self.debug_keys = debug_keys
        self._cache: dict[Path, tuple[dict[str, Any], pd.DataFrame, np.ndarray | None, np.ndarray | None, np.ndarray | None, str]] = {}
        self._busy = False

        self.fig = plt.figure(figsize=(16, 10), constrained_layout=True)
        try:
            self.fig.canvas.manager.set_window_title("LFP z-transform viewer STABLE")
        except Exception:
            pass
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click_focus)
        self.force_keyboard_focus()
        self.draw()

    def force_keyboard_focus(self) -> None:
        """Best-effort keyboard focus for common Matplotlib GUI backends."""
        try:
            canvas = self.fig.canvas
            # Qt backends
            if hasattr(canvas, "setFocusPolicy") and hasattr(canvas, "setFocus"):
                try:
                    from matplotlib.backends.qt_compat import QtCore
                    canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
                except Exception:
                    try:
                        canvas.setFocusPolicy(2)
                    except Exception:
                        pass
                canvas.setFocus()
            # Tk backends
            widget = getattr(canvas, "_tkcanvas", None)
            if widget is not None and hasattr(widget, "focus_set"):
                widget.focus_set()
        except Exception:
            pass

    def on_click_focus(self, event) -> None:
        self.force_keyboard_focus()

    @property
    def current_filter(self) -> ZFilter:
        return FILTERS[self.filter_index % len(FILTERS)]

    def current_probe_dir(self) -> Path | None:
        if not self.probe_dirs:
            return None
        self.probe_index %= len(self.probe_dirs)
        return self.probe_dirs[self.probe_index]

    def load_current_probe(self):
        probe_dir = self.current_probe_dir()
        if probe_dir is None:
            return None
        if probe_dir not in self._cache:
            metadata = read_json(probe_dir / "metadata.json") | read_json(probe_dir / "DONE.json")
            scores = load_scores(probe_dir / "erp_channel_scores.csv")
            anim_map, inanim_map, time_vec, debug = infer_maps(probe_dir / NPZ_FILENAME)
            self._cache[probe_dir] = (metadata, scores, anim_map, inanim_map, time_vec, debug)
        return probe_dir, *self._cache[probe_dir]

    def draw_empty(self, message: str) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.axis("off")
        self.fig.canvas.draw_idle()
        self.force_keyboard_focus()

    def draw(self) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            self.fig.clear()
            loaded = self.load_current_probe()
            if loaded is None:
                self.draw_empty(f"No NPZ probe outputs found.\nRoot:\n{self.root}")
                return

            probe_dir, metadata, scores, anim_map, inanim_map, time_vec, debug = loaded
            if anim_map is None or inanim_map is None:
                self.draw_empty(f"Could not find animate/inanimate arrays in:\n{probe_dir / NPZ_FILENAME}\n\n{debug}")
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

            filt = self.current_filter
            y_anim = zfilter(animate, filt)
            y_inanim = zfilter(inanimate, filt)
            y_diff = y_anim - y_inanim

            gs = GridSpec(3, 3, figure=self.fig, width_ratios=[1.0, 1.35, 1.35], height_ratios=[1, 1, 1], wspace=0.28, hspace=0.35)

            ax_text = self.fig.add_subplot(gs[:, 0])
            ax_text.axis("off")
            channel_id = "—"
            row_text = ""
            if not scores.empty:
                row = scores.iloc[min(ch, len(scores) - 1)]
                if "channel_id" in row.index:
                    channel_id = row["channel_id"]
                useful = [
                    "difference_coherence_power_score",
                    "difference_rms_score_window",
                    "animate_rms_score_window",
                    "inanimate_rms_score_window",
                    "inanimate_minus_animate_cancellation_index_score",
                ]
                for col in useful:
                    if col in row.index:
                        row_text += f"{col}: {safe_float(row[col]):.4g}\n"

            m_anim = waveform_metrics(y_anim)
            m_inanim = waveform_metrics(y_inanim)
            m_diff = waveform_metrics(y_diff)
            zeros_txt, poles_txt = pole_zero_text(filt)
            text = f"""
Z-transform LFP viewer — STABLE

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

Mouse wheel:
scroll up/down = channel up/down

Tip: click once inside the plot if keys stop.
"""
            ax_text.text(0.02, 0.98, text, ha="left", va="top", family="monospace", fontsize=8.3, transform=ax_text.transAxes)

            ax_raw = self.fig.add_subplot(gs[0, 1])
            ax_raw.plot(t, animate, label="animate avg")
            ax_raw.plot(t, inanimate, label="inanimate avg", alpha=0.8)
            ax_raw.set_title("Raw condition averages")
            ax_raw.set_xlabel("Time (s)")
            ax_raw.set_ylabel("LFP")
            ax_raw.legend(fontsize=8)

            ax_raw_diff = self.fig.add_subplot(gs[0, 2])
            ax_raw_diff.plot(t, diff)
            ax_raw_diff.axhline(0, linewidth=0.8)
            ax_raw_diff.set_title("Raw animate - inanimate")
            ax_raw_diff.set_xlabel("Time (s)")
            ax_raw_diff.set_ylabel("Δ LFP")

            ax_filt = self.fig.add_subplot(gs[1, 1])
            ax_filt.plot(t, y_anim, label="H(z) animate")
            ax_filt.plot(t, y_inanim, label="H(z) inanimate", alpha=0.8)
            ax_filt.set_title("After z-domain filter")
            ax_filt.set_xlabel("Time (s)")
            ax_filt.set_ylabel("filtered LFP")
            ax_filt.legend(fontsize=8)

            ax_filt_diff = self.fig.add_subplot(gs[1, 2])
            ax_filt_diff.plot(t, y_diff)
            ax_filt_diff.axhline(0, linewidth=0.8)
            ax_filt_diff.set_title("Filtered animate - inanimate")
            ax_filt_diff.set_xlabel("Time (s)")
            ax_filt_diff.set_ylabel("filtered Δ")

            ax_freq = self.fig.add_subplot(gs[2, 1])
            w, h = signal.freqz(filt.b, filt.a, worN=2048, fs=fs)
            ax_freq.plot(w, np.abs(h))
            ax_freq.set_title("Frequency response |H(e^{iω})|")
            ax_freq.set_xlabel("Frequency (Hz)")
            ax_freq.set_ylabel("gain")
            ax_freq.set_xlim(0, fs / 2)

            ax_pz = self.fig.add_subplot(gs[2, 2])
            theta = np.linspace(0, 2 * np.pi, 512)
            ax_pz.plot(np.cos(theta), np.sin(theta), linestyle="--", linewidth=1)
            zeros = np.roots(filt.b) if len(filt.b) > 1 else np.array([])
            poles = np.roots(filt.a) if len(filt.a) > 1 else np.array([])
            handles = []
            labels = []
            if zeros.size:
                sc = ax_pz.scatter(zeros.real, zeros.imag, marker="o", s=70)
                handles.append(sc); labels.append("zeros")
            if poles.size:
                sc = ax_pz.scatter(poles.real, poles.imag, marker="x", s=80)
                handles.append(sc); labels.append("poles")
            if handles:
                ax_pz.legend(handles, labels, fontsize=8, loc="best")
            ax_pz.axhline(0, linewidth=0.8)
            ax_pz.axvline(0, linewidth=0.8)
            ax_pz.set_aspect("equal", adjustable="box")
            ax_pz.set_title("Pole-zero view in z-plane")
            ax_pz.set_xlabel("Re(z)")
            ax_pz.set_ylabel("Im(z)")
            ax_pz.set_xlim(-1.4, 1.4)
            ax_pz.set_ylim(-1.4, 1.4)

            self.fig.suptitle(f"{probe_dir.name} | channel {ch} | {filt.equation}", fontsize=13)
            self.fig.canvas.draw_idle()
            self.force_keyboard_focus()
        finally:
            self._busy = False

    def step_probe(self, delta: int) -> None:
        if self.probe_dirs:
            self.probe_index = (self.probe_index + delta) % len(self.probe_dirs)
            print(f"probe {self.probe_index + 1}/{len(self.probe_dirs)}")
            self.draw()

    def step_channel(self, delta: int) -> None:
        self.channel_index = max(0, self.channel_index + delta)
        print(f"channel {self.channel_index}")
        self.draw()

    def step_filter(self, delta: int) -> None:
        self.filter_index = (self.filter_index + delta) % len(FILTERS)
        print(f"filter {self.filter_index + 1}/{len(FILTERS)}: {self.current_filter.name}")
        self.draw()

    def reload(self) -> None:
        old = self.probe_dirs[self.probe_index] if self.probe_dirs else None
        self.probe_dirs = discover_probe_dirs(self.root)
        self._cache.clear()
        if old in self.probe_dirs:
            self.probe_index = self.probe_dirs.index(old)
        else:
            self.probe_index = min(self.probe_index, max(len(self.probe_dirs) - 1, 0))
        print(f"reloaded {len(self.probe_dirs)} probe folders")
        self.draw()

    def on_scroll(self, event) -> None:
        # Mouse wheel gives a backup navigation path even when keyboard focus is grumpy.
        if getattr(event, "button", None) == "up":
            self.step_channel(1)
        elif getattr(event, "button", None) == "down":
            self.step_channel(-1)

    def on_key(self, event) -> None:
        raw_key = event.key or ""
        key = raw_key.lower()
        if self.debug_keys:
            print(f"KEY: raw={raw_key!r} lower={key!r}")
        if key in {"right", "n", " ", "space"}:
            self.step_probe(1)
        elif key in {"left", "p", "backspace"}:
            self.step_probe(-1)
        elif key in {"up", "k"}:
            self.step_channel(1)
        elif key in {"down", "j"}:
            self.step_channel(-1)
        elif raw_key in {"F", "shift+f"}:
            self.step_filter(-1)
        elif key == "f":
            self.step_filter(1)
        elif key == "r":
            self.reload()
        elif key in {"escape", "q"}:
            plt.close(self.fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive z-transform GUI for LFP animate/inanimate ERP maps.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT, help=f"ERP output root. Default: {DEFAULT_OUTPUT_ROOT}")
    parser.add_argument("--channel", type=int, default=0, help="Starting channel index, zero-based.")
    parser.add_argument("--debug-keys", action="store_true", help="Print every Matplotlib key event to the terminal.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ZTransformViewer(root=args.root, start_channel=args.channel, debug_keys=args.debug_keys)
    plt.show()


if __name__ == "__main__":
    main()
