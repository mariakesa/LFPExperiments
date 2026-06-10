"""
decode_concat_lfp_logreg.py

Run animate/inanimate decoding from already processed Allen Neuropixels LFP
bandpower folders.

This script:
------------
1. Finds processed session/probe folders under INPUT_ROOT.
2. Loads lfp_natural_scenes_bandpower_features.npz from each completed folder.
3. Groups probes by session_id.
4. Concatenates channels across probes within each session.
5. Flattens channel x band features.
6. Runs logistic regression with leave-one-image-out cross-validation.
7. Saves predictions, metrics, and a summary CSV.

Expected input folder structure:
--------------------------------
INPUT_ROOT/
  session_<SESSION_ID>__probe_<PROBE_ID>__<PROBE_NAME>/
    lfp_natural_scenes_bandpower_features.npz
    DONE.json

Each .npz should contain:
-------------------------
X_power:
    shape = (n_presentations, n_channels, n_bands)

y:
    shape = (n_presentations,)
    0 = inanimate
    1 = animate

image_indices:
    shape = (n_presentations,)

presentation_ids:
    shape = (n_presentations,)

channel_ids:
    shape = (n_channels,)

band_names:
    shape = (n_bands,)

Output:
-------
DECODER_OUTPUT_ROOT/
  session_<SESSION_ID>/
    concat_logreg_predictions.csv
    concat_logreg_metrics.json
    concat_logreg_coefficients.npz
    DONE.json

DECODER_OUTPUT_ROOT/
  concat_logreg_summary.csv
"""

from __future__ import annotations

import json
import re
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Config
# =============================================================================

INPUT_ROOT = Path(
    "/media/maria/notsudata/NeuropixelDataProc/"
    "lfp_natural_scenes_all_probes_streaming"
)

DECODER_OUTPUT_ROOT = Path(
    "/media/maria/notsudata/NeuropixelDataProc/"
    "lfp_natural_scenes_concat_logreg_decoder"
)
DECODER_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

FEATURE_FILE_NAME = "lfp_natural_scenes_bandpower_features.npz"

SKIP_ALREADY_DONE = True

# For testing one session first:
# SESSION_IDS = [739448407]
SESSION_IDS: Optional[list[int]] = None

# Logistic regression settings.
LOGREG_C = 1.0
LOGREG_MAX_ITER = 5000
LOGREG_SOLVER = "liblinear"
LOGREG_CLASS_WEIGHT = "balanced"

# Save coefficients from the final model trained on all data.
SAVE_FINAL_COEFFICIENTS = True


# =============================================================================
# Utilities
# =============================================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [json_safe(v) for v in obj]

    if isinstance(obj, tuple):
        return [json_safe(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        x = float(obj)
        if np.isnan(x) or np.isinf(x):
            return None
        return x

    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    return obj


def parse_session_probe_from_folder(folder: Path) -> dict[str, Any]:
    """
    Parse folders like:
        session_715093703__probe_810755797__probe_810755797
        session_739448407__probe_123__probeA
    """
    pattern = r"session_(\d+)__probe_(\d+)__(.+)"
    match = re.match(pattern, folder.name)

    if match is None:
        raise ValueError(f"Could not parse session/probe from folder name: {folder.name}")

    return {
        "session_id": int(match.group(1)),
        "probe_id": int(match.group(2)),
        "probe_name": str(match.group(3)),
    }


def session_output_dir(session_id: int) -> Path:
    return DECODER_OUTPUT_ROOT / f"session_{session_id}"


def done_json_path(out_dir: Path) -> Path:
    return out_dir / "DONE.json"


def error_json_path(out_dir: Path) -> Path:
    return out_dir / "ERROR.json"


def metrics_json_path(out_dir: Path) -> Path:
    return out_dir / "concat_logreg_metrics.json"


def predictions_csv_path(out_dir: Path) -> Path:
    return out_dir / "concat_logreg_predictions.csv"


def coefficients_npz_path(out_dir: Path) -> Path:
    return out_dir / "concat_logreg_coefficients.npz"


def is_done(out_dir: Path) -> bool:
    return done_json_path(out_dir).exists() and predictions_csv_path(out_dir).exists()


# =============================================================================
# Discovery
# =============================================================================

def discover_feature_files(input_root: Path) -> pd.DataFrame:
    """
    Find all completed feature files under INPUT_ROOT.
    """
    rows = []

    for feature_path in sorted(input_root.glob(f"session_*__probe_*__*/{FEATURE_FILE_NAME}")):
        folder = feature_path.parent

        try:
            parsed = parse_session_probe_from_folder(folder)
        except ValueError:
            continue

        done_path = folder / "DONE.json"

        rows.append(
            {
                "session_id": parsed["session_id"],
                "probe_id": parsed["probe_id"],
                "probe_name": parsed["probe_name"],
                "folder": str(folder),
                "feature_path": str(feature_path),
                "has_done_json": done_path.exists(),
            }
        )

    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise FileNotFoundError(
            f"No feature files found under {input_root} matching {FEATURE_FILE_NAME}"
        )

    if SESSION_IDS is not None:
        session_set = set(map(int, SESSION_IDS))
        df = df[df["session_id"].isin(session_set)].copy()

    df = df.sort_values(["session_id", "probe_name", "probe_id"]).reset_index(drop=True)

    return df


# =============================================================================
# Loading and concatenation
# =============================================================================

def load_one_probe_npz(path: str) -> dict[str, Any]:
    """
    Load one processed probe feature file.
    """
    data = np.load(path, allow_pickle=True)

    required = [
        "X_power",
        "y",
        "image_indices",
        "presentation_ids",
        "channel_ids",
        "band_names",
    ]

    missing = [k for k in required if k not in data.files]
    if missing:
        raise KeyError(f"Missing keys in {path}: {missing}. Found: {data.files}")

    X_power = np.asarray(data["X_power"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64)
    image_indices = np.asarray(data["image_indices"], dtype=np.int64)
    presentation_ids = np.asarray(data["presentation_ids"])
    channel_ids = np.asarray(data["channel_ids"])
    band_names = np.asarray(data["band_names"]).astype(str)

    if X_power.ndim != 3:
        raise ValueError(f"Expected X_power 3D, got shape {X_power.shape} in {path}")

    if X_power.shape[0] != y.shape[0]:
        raise ValueError(f"X_power/y presentation mismatch in {path}")

    if X_power.shape[0] != image_indices.shape[0]:
        raise ValueError(f"X_power/image_indices presentation mismatch in {path}")

    if X_power.shape[0] != presentation_ids.shape[0]:
        raise ValueError(f"X_power/presentation_ids presentation mismatch in {path}")

    if X_power.shape[1] != channel_ids.shape[0]:
        raise ValueError(f"X_power/channel_ids mismatch in {path}")

    if X_power.shape[2] != band_names.shape[0]:
        raise ValueError(f"X_power/band_names mismatch in {path}")

    return {
        "X_power": X_power,
        "y": y,
        "image_indices": image_indices,
        "presentation_ids": presentation_ids,
        "channel_ids": channel_ids,
        "band_names": band_names,
    }


def assert_same_vector(name: str, reference: np.ndarray, other: np.ndarray, path: str) -> None:
    if reference.shape != other.shape:
        raise ValueError(
            f"{name} shape mismatch for {path}: "
            f"{other.shape} vs reference {reference.shape}"
        )

    if not np.array_equal(reference, other):
        raise ValueError(f"{name} values do not match reference for {path}")


def load_and_concat_session(session_df: pd.DataFrame) -> dict[str, Any]:
    """
    Load all probes for one session and concatenate channels.

    Concatenation:
        X_concat = np.concatenate([X_probeA, X_probeB, ...], axis=1)

    Result:
        X_concat shape = (presentations, total_channels_across_probes, bands)
    """
    if len(session_df) == 0:
        raise ValueError("Empty session_df")

    session_id = int(session_df["session_id"].iloc[0])

    loaded = []
    probe_metadata = []

    print(f"Loading {len(session_df)} probe files for session {session_id}")

    for _, row in session_df.iterrows():
        feature_path = str(row["feature_path"])
        probe_id = int(row["probe_id"])
        probe_name = str(row["probe_name"])

        print(f"  Loading probe {probe_name}/{probe_id}")
        item = load_one_probe_npz(feature_path)

        loaded.append(item)

        probe_metadata.append(
            {
                "probe_id": probe_id,
                "probe_name": probe_name,
                "feature_path": feature_path,
                "n_channels": int(item["X_power"].shape[1]),
            }
        )

    ref = loaded[0]

    for item, row in zip(loaded[1:], session_df.iloc[1:].to_dict("records")):
        feature_path = str(row["feature_path"])

        assert_same_vector("y", ref["y"], item["y"], feature_path)
        assert_same_vector("image_indices", ref["image_indices"], item["image_indices"], feature_path)
        assert_same_vector("presentation_ids", ref["presentation_ids"], item["presentation_ids"], feature_path)
        assert_same_vector("band_names", ref["band_names"], item["band_names"], feature_path)

    X_concat = np.concatenate([item["X_power"] for item in loaded], axis=1)

    all_channel_ids = []
    all_probe_ids = []
    all_probe_names = []

    for item, meta in zip(loaded, probe_metadata):
        ch_ids = item["channel_ids"]
        all_channel_ids.append(ch_ids)
        all_probe_ids.extend([meta["probe_id"]] * len(ch_ids))
        all_probe_names.extend([meta["probe_name"]] * len(ch_ids))

    channel_ids_concat = np.concatenate(all_channel_ids)

    return {
        "session_id": session_id,
        "X_power_concat": X_concat,
        "y": ref["y"],
        "image_indices": ref["image_indices"],
        "presentation_ids": ref["presentation_ids"],
        "band_names": ref["band_names"],
        "channel_ids_concat": channel_ids_concat,
        "channel_probe_ids": np.asarray(all_probe_ids),
        "channel_probe_names": np.asarray(all_probe_names),
        "probe_metadata": probe_metadata,
    }


# =============================================================================
# Decoding
# =============================================================================

def make_classifier() -> Pipeline:
    """
    Logistic regression pipeline.

    Imputer is mostly defensive, because extraction should already replace NaNs.
    StandardScaler is important because frequency bands can differ in scale.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    C=LOGREG_C,
                    solver=LOGREG_SOLVER,
                    max_iter=LOGREG_MAX_ITER,
                    class_weight=LOGREG_CLASS_WEIGHT,
                    random_state=0,
                ),
            ),
        ]
    )


def run_leave_one_image_out_logreg(
    X_flat: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Leave-one-image-out cross-validated logistic regression.
    """
    unique_groups = np.unique(groups)

    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 unique image groups for grouped CV")

    if len(np.unique(y)) < 2:
        raise ValueError("Need both classes in y")

    logo = LeaveOneGroupOut()

    y_true_all = []
    y_pred_all = []
    y_score_all = []
    group_all = []
    fold_rows = []

    n_folds = logo.get_n_splits(X_flat, y, groups)

    print(f"Running LeaveOneGroupOut CV with {n_folds} folds")
    print(f"X_flat shape: {X_flat.shape}")
    print(f"Class counts [inanimate, animate]: {np.bincount(y)}")

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_flat, y, groups), start=1):
        test_group = np.unique(groups[test_idx])

        if len(test_group) != 1:
            raise RuntimeError("LeaveOneGroupOut produced test set with multiple groups")

        clf = make_classifier()
        clf.fit(X_flat[train_idx], y[train_idx])

        y_pred = clf.predict(X_flat[test_idx])
        y_score = clf.predict_proba(X_flat[test_idx])[:, 1]

        y_true_fold = y[test_idx]
        group_value = int(test_group[0])

        fold_acc = accuracy_score(y_true_fold, y_pred)

        # Fold AUC is undefined if a held-out image has only one class.
        # In this design, each image has one label, so fold AUC is usually undefined.
        # We compute global AUC across all held-out predictions later.
        fold_rows.append(
            {
                "fold": fold_idx,
                "held_out_image_index": group_value,
                "n_test": int(len(test_idx)),
                "test_label_counts_inanimate": int((y_true_fold == 0).sum()),
                "test_label_counts_animate": int((y_true_fold == 1).sum()),
                "fold_accuracy": float(fold_acc),
            }
        )

        y_true_all.append(y_true_fold)
        y_pred_all.append(y_pred)
        y_score_all.append(y_score)
        group_all.append(groups[test_idx])

        if fold_idx % 10 == 0 or fold_idx == n_folds:
            left = n_folds - fold_idx
            print(f"  CV folds done: {fold_idx}/{n_folds}; left: {left}")

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)
    y_score_all = np.concatenate(y_score_all)
    group_all = np.concatenate(group_all)

    acc = accuracy_score(y_true_all, y_pred_all)
    bal_acc = balanced_accuracy_score(y_true_all, y_pred_all)

    if len(np.unique(y_true_all)) == 2:
        auc = roc_auc_score(y_true_all, y_score_all)
    else:
        auc = np.nan

    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])

    predictions = pd.DataFrame(
        {
            "y_true": y_true_all.astype(int),
            "y_pred": y_pred_all.astype(int),
            "y_score_animate": y_score_all.astype(float),
            "image_index": group_all.astype(int),
        }
    )

    fold_df = pd.DataFrame(fold_rows)

    metrics = {
        "n_samples": int(X_flat.shape[0]),
        "n_features": int(X_flat.shape[1]),
        "n_unique_images": int(len(unique_groups)),
        "n_folds": int(n_folds),
        "class_counts_inanimate_animate": np.bincount(y).astype(int).tolist(),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "auc": None if np.isnan(auc) else float(auc),
        "confusion_matrix_labels_0_1": cm.astype(int).tolist(),
        "mean_fold_accuracy": float(fold_df["fold_accuracy"].mean()),
        "std_fold_accuracy": float(fold_df["fold_accuracy"].std(ddof=1)),
    }

    return predictions, metrics


def train_final_model_and_get_coefficients(
    X_flat: np.ndarray,
    y: np.ndarray,
    n_channels: int,
    n_bands: int,
) -> dict[str, np.ndarray]:
    """
    Train final model on all data and return coefficient tensor.

    Coefficients are in standardized feature space because the model is inside
    a scaler pipeline. Good for inspecting relative predictive weights, but be
    careful with scientific interpretation.
    """
    clf = make_classifier()
    clf.fit(X_flat, y)

    logreg = clf.named_steps["logreg"]

    coef_flat = logreg.coef_[0].astype(np.float32)
    coef_channel_band = coef_flat.reshape(n_channels, n_bands)

    return {
        "coef_flat": coef_flat,
        "coef_channel_band": coef_channel_band,
        "intercept": np.asarray(logreg.intercept_, dtype=np.float32),
    }


# =============================================================================
# One session
# =============================================================================

def run_one_session(session_id: int, session_df: pd.DataFrame, job_idx: int, n_jobs: int) -> dict[str, Any]:
    out_dir = session_output_dir(session_id)

    if SKIP_ALREADY_DONE and is_done(out_dir):
        print(f"\n[{job_idx}/{n_jobs}] Session {session_id}: SKIP already decoded")
        return {
            "session_id": session_id,
            "status": "skipped_done",
            "out_dir": str(out_dir),
        }

    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"[{job_idx}/{n_jobs}] Decoding session {session_id}")
    print("=" * 80)

    try:
        session_data = load_and_concat_session(session_df)

        X_power = session_data["X_power_concat"]
        y = session_data["y"]
        image_indices = session_data["image_indices"]
        presentation_ids = session_data["presentation_ids"]
        band_names = session_data["band_names"]
        channel_ids = session_data["channel_ids_concat"]
        channel_probe_ids = session_data["channel_probe_ids"]
        channel_probe_names = session_data["channel_probe_names"]
        probe_metadata = session_data["probe_metadata"]

        n_presentations, n_channels, n_bands = X_power.shape

        X_flat = X_power.reshape(n_presentations, n_channels * n_bands)

        print("Concatenated session feature shape:")
        print(f"  X_power:      {X_power.shape}")
        print(f"  X_flat:       {X_flat.shape}")
        print(f"  y:            {y.shape}")
        print(f"  image groups: {len(np.unique(image_indices))}")
        print(f"  probes:       {len(probe_metadata)}")
        print(f"  channels:     {n_channels}")
        print(f"  bands:        {list(band_names)}")

        predictions, metrics = run_leave_one_image_out_logreg(
            X_flat=X_flat,
            y=y,
            groups=image_indices,
        )

        predictions["presentation_id"] = presentation_ids
        predictions.to_csv(predictions_csv_path(out_dir), index=False)

        metrics.update(
            {
                "created_at": now_iso(),
                "session_id": int(session_id),
                "n_probes": int(len(probe_metadata)),
                "n_channels_concat": int(n_channels),
                "n_bands": int(n_bands),
                "band_names": list(map(str, band_names)),
                "probe_metadata": probe_metadata,
                "logreg": {
                    "C": float(LOGREG_C),
                    "solver": LOGREG_SOLVER,
                    "max_iter": int(LOGREG_MAX_ITER),
                    "class_weight": LOGREG_CLASS_WEIGHT,
                },
                "cv": "LeaveOneGroupOut grouped by image_indices",
            }
        )

        with open(metrics_json_path(out_dir), "w") as f:
            json.dump(json_safe(metrics), f, indent=2)

        if SAVE_FINAL_COEFFICIENTS:
            coefs = train_final_model_and_get_coefficients(
                X_flat=X_flat,
                y=y,
                n_channels=n_channels,
                n_bands=n_bands,
            )

            np.savez_compressed(
                coefficients_npz_path(out_dir),
                coef_flat=coefs["coef_flat"],
                coef_channel_band=coefs["coef_channel_band"],
                intercept=coefs["intercept"],
                channel_ids=channel_ids,
                channel_probe_ids=channel_probe_ids,
                channel_probe_names=channel_probe_names,
                band_names=band_names,
            )

        done = {
            "status": "done",
            "created_at": now_iso(),
            "session_id": int(session_id),
            "metrics_path": str(metrics_json_path(out_dir)),
            "predictions_path": str(predictions_csv_path(out_dir)),
        }

        with open(done_json_path(out_dir), "w") as f:
            json.dump(json_safe(done), f, indent=2)

        print("\nSession result:")
        print(f"  accuracy:          {metrics['accuracy']:.4f}")
        print(f"  balanced_accuracy: {metrics['balanced_accuracy']:.4f}")
        print(f"  auc:               {metrics['auc']}")
        print(f"  saved to:          {out_dir}")

        return {
            "session_id": session_id,
            "status": "done",
            "out_dir": str(out_dir),
            "n_samples": metrics["n_samples"],
            "n_features": metrics["n_features"],
            "n_probes": metrics["n_probes"],
            "n_channels_concat": metrics["n_channels_concat"],
            "n_unique_images": metrics["n_unique_images"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "auc": metrics["auc"],
        }

    except Exception as e:
        err = {
            "status": "error",
            "created_at": now_iso(),
            "session_id": int(session_id),
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": traceback.format_exc(),
        }

        with open(error_json_path(out_dir), "w") as f:
            json.dump(json_safe(err), f, indent=2)

        print(f"ERROR in session {session_id}: {type(e).__name__}: {e}")
        print(f"Error written to: {error_json_path(out_dir)}")

        return {
            "session_id": session_id,
            "status": "error",
            "out_dir": str(out_dir),
            "error": str(e),
        }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    print("=" * 80)
    print("Concat-channel LFP animate/inanimate logistic regression decoder")
    print("=" * 80)
    print(f"Started at: {now_iso()}")
    print(f"Input root:  {INPUT_ROOT}")
    print(f"Output root: {DECODER_OUTPUT_ROOT}")

    feature_df = discover_feature_files(INPUT_ROOT)

    discovered_path = DECODER_OUTPUT_ROOT / "discovered_feature_files.csv"
    feature_df.to_csv(discovered_path, index=False)

    print("\nDiscovered processed feature files:")
    print(f"  files:    {len(feature_df)}")
    print(f"  sessions: {feature_df['session_id'].nunique()}")
    print(f"  table:    {discovered_path}")

    session_ids = sorted(feature_df["session_id"].unique().tolist())

    jobs_to_run = []

    for session_id in session_ids:
        out_dir = session_output_dir(int(session_id))
        done = is_done(out_dir)

        if SKIP_ALREADY_DONE and done:
            continue

        jobs_to_run.append(int(session_id))

    n_total_sessions = len(session_ids)
    n_done_existing = n_total_sessions - len(jobs_to_run)
    n_to_run = len(jobs_to_run)

    print("\nJob summary:")
    print(f"  total sessions discovered: {n_total_sessions}")
    print(f"  already decoded:           {n_done_existing}")
    print(f"  left to decode:            {n_to_run}")

    if n_to_run == 0:
        print("Nothing left to decode. Goblin has eaten responsibly.")
        return

    results = []

    for job_idx, session_id in enumerate(jobs_to_run, start=1):
        left_after = n_to_run - job_idx

        print("\n" + "#" * 80)
        print(
            f"MASTER PROGRESS: starting session job {job_idx}/{n_to_run}; "
            f"left after this: {left_after}"
        )
        print("#" * 80)

        session_df = feature_df[feature_df["session_id"] == session_id].copy()

        result = run_one_session(
            session_id=session_id,
            session_df=session_df,
            job_idx=job_idx,
            n_jobs=n_to_run,
        )

        results.append(result)

        results_df = pd.DataFrame(results)
        so_far_path = DECODER_OUTPUT_ROOT / "concat_logreg_summary_so_far.csv"
        results_df.to_csv(so_far_path, index=False)

        n_done = int((results_df["status"] == "done").sum())
        n_error = int((results_df["status"] == "error").sum())
        n_skipped = int((results_df["status"] == "skipped_done").sum())
        n_finished = len(results_df)
        n_left = n_to_run - n_finished

        print("\nProgress update:")
        print(f"  finished this run: {n_finished}/{n_to_run}")
        print(f"  successful:         {n_done}")
        print(f"  skipped:            {n_skipped}")
        print(f"  errors:             {n_error}")
        print(f"  left:               {n_left}")
        print(f"  summary so far:     {so_far_path}")

    final_df = pd.DataFrame(results)
    final_path = DECODER_OUTPUT_ROOT / "concat_logreg_summary.csv"
    final_df.to_csv(final_path, index=False)

    print("\n" + "=" * 80)
    print("DECODING COMPLETE")
    print("=" * 80)
    print(f"Finished at: {now_iso()}")
    print(f"Final summary: {final_path}")

    if "status" in final_df.columns:
        print("\nFinal status counts:")
        print(final_df["status"].value_counts(dropna=False))

    if "auc" in final_df.columns:
        done_df = final_df[final_df["status"] == "done"].copy()

        if len(done_df):
            print("\nAUC summary over completed sessions:")
            print(done_df["auc"].describe())


if __name__ == "__main__":
    main()