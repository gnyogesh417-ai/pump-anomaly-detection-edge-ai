"""Replay the 4 held-out SKAB test files through the exact production pipeline."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src import config
from src.data_loader import load_csv, load_split
from src.preprocessing import Preprocessor, clean
from src.scoring import StreamingDetector, error_to_score, load_thresholds


@dataclass
class ProductionPipeline:
    """Loaded production inference components for a feature profile."""

    profile: str
    features: list[str]
    preproc: Preprocessor
    thresholds: dict[str, float]
    backend_name: str
    compute_errors: Callable[[np.ndarray], np.ndarray]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Replay held-out test files through the production scoring pipeline."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=config.PROFILE,
        choices=sorted(config.PROFILES),
        help="Feature profile to evaluate (default: %(default)s).",
    )
    return parser.parse_args()


def load_production_pipeline(profile: str) -> ProductionPipeline:
    """Load preprocessor, thresholds, and TFLite (or Keras) inference backend."""
    features = config.get_features(profile)
    models_dir = config.get_models_dir(profile)
    preproc = Preprocessor.load(models_dir / "preproc.json")
    thresholds = load_thresholds(models_dir / "thresholds.json")

    tflite_path = models_dir / "pump_ensemble.tflite"
    if tflite_path.exists():
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        def compute_errors(X: np.ndarray) -> np.ndarray:
            errs = np.empty(len(X), dtype=np.float64)
            for idx in range(len(X)):
                interpreter.set_tensor(in_idx, X[idx : idx + 1].astype(np.float32))
                interpreter.invoke()
                errs[idx] = float(np.squeeze(interpreter.get_tensor(out_idx)))
            return errs

        backend_name = f"TFLite ({tflite_path.as_posix()})"
    else:
        keras_models = [
            keras.models.load_model(models_dir / f"ae_{i}.keras")
            for i in range(config.N_MODELS)
        ]

        def compute_errors(X: np.ndarray) -> np.ndarray:
            X_f32 = np.asarray(X, dtype=np.float32)
            per_model = []
            for model in keras_models:
                recon = model(X_f32, training=False).numpy()
                per_model.append(np.mean(np.square(X_f32 - recon), axis=1))
            return np.mean(per_model, axis=0)

        backend_name = f"Keras ensemble ({len(keras_models)} models)"

    return ProductionPipeline(
        profile=profile,
        features=features,
        preproc=preproc,
        thresholds=thresholds,
        backend_name=backend_name,
        compute_errors=compute_errors,
    )


def replay_dataframe(
    df: pd.DataFrame,
    pipeline: ProductionPipeline,
    apply_clean: bool = True,
) -> pd.DataFrame:
    """Run cleaning, scaling, model inference, and StreamingDetector on one recording."""
    if apply_clean:
        df_proc, _ = clean(df, features=pipeline.features)
    else:
        df_proc = df.reset_index(drop=True)

    X = pipeline.preproc.transform(df_proc)
    errors = pipeline.compute_errors(X)

    detector = StreamingDetector(
        t_low=pipeline.thresholds["t_low"],
        t_high=pipeline.thresholds["t_high"],
        t_max=pipeline.thresholds["t_max"],
        k_consecutive=config.K_CONSECUTIVE,
    )

    scores = np.empty(len(errors), dtype=np.float64)
    bands: list[str] = []
    alerts = np.zeros(len(errors), dtype=bool)
    for idx, err in enumerate(errors):
        score, band, alert = detector.update(float(err))
        scores[idx] = score
        bands.append(band)
        alerts[idx] = alert

    true_labels = (
        df_proc["anomaly"].to_numpy(dtype=int)
        if "anomaly" in df_proc.columns
        else np.zeros(len(df_proc), dtype=int)
    )
    return pd.DataFrame(
        {
            "index": np.arange(len(df_proc), dtype=int),
            "error": errors,
            "score": scores,
            "band": bands,
            "alert": alerts.astype(int),
            "true_label": true_labels,
        }
    )


def count_false_alarm_episodes(alerts: np.ndarray, labels: np.ndarray) -> int:
    """Count alert episodes that start while the true label is 0."""
    alert_b = np.asarray(alerts, dtype=bool)
    y_arr = np.asarray(labels, dtype=int)
    if len(alert_b) == 0:
        return 0
    starts = alert_b & np.concatenate(([True], ~alert_b[:-1]))
    return int(np.sum(starts & (y_arr == 0)))


def plot_replay(
    title: str,
    scores: np.ndarray,
    alerts: np.ndarray,
    true_labels: np.ndarray | None,
    out_path: Path,
    fault_window: tuple[int, int] | None = None,
) -> None:
    """Save a score-vs-time plot with shaded bands, true-anomaly bar, and alert bar."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(scores))

    fig, (ax_score, ax_bars) = plt.subplots(
        2,
        1,
        figsize=(12, 5.0),
        sharex=True,
        gridspec_kw={"height_ratios": [4.0, 1.0], "hspace": 0.12},
    )

    ax_score.axhspan(0, 30, color="#2ecc71", alpha=0.14, label="Normal (0-30)")
    ax_score.axhspan(30, 70, color="#f39c12", alpha=0.16, label="Warning (31-70)")
    ax_score.axhspan(70, 100, color="#e74c3c", alpha=0.14, label="Anomaly (71-100)")
    if fault_window is not None:
        ax_score.axvspan(
            fault_window[0],
            fault_window[1],
            color="#95a5a6",
            alpha=0.18,
            label="Fault Window",
        )
    ax_score.axhline(30, color="#27ae60", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_score.axhline(70, color="#c0392b", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_score.plot(x, scores, color="#1f4e79", linewidth=1.2, label="Score (%)")
    ax_score.set_ylim(0, 102)
    ax_score.set_ylabel("Score (%)")
    ax_score.set_title(title)
    ax_score.legend(loc="upper left", ncol=5, fontsize=8, framealpha=0.9)
    ax_score.grid(axis="x", linestyle=":", alpha=0.4)

    if true_labels is not None:
        ax_bars.fill_between(
            x,
            0.55,
            0.95,
            where=(np.asarray(true_labels, dtype=int) == 1),
            step="mid",
            color="#c0392b",
            alpha=0.85,
        )
    ax_bars.fill_between(
        x,
        0.05,
        0.45,
        where=np.asarray(alerts, dtype=bool),
        step="mid",
        color="#2980b9",
        alpha=0.85,
    )
    ax_bars.set_ylim(0, 1)
    ax_bars.set_yticks([0.25, 0.75])
    ax_bars.set_yticklabels(["Alert", "True Anomaly"], fontsize=9)
    ax_bars.set_xlabel("Reading Index (1 Hz)")
    ax_bars.grid(axis="x", linestyle=":", alpha=0.4)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_holdout(profile: str) -> pd.DataFrame:
    """Replay all 4 holdout test files for a profile and save summary CSV and PNGs."""
    pipeline = load_production_pipeline(profile)
    models_dir = config.get_models_dir(profile)
    split = load_split(models_dir / "split.json")
    out_dir = config.get_results_dir(profile) / "holdout"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Holdout Replay | profile={profile} | backend={pipeline.backend_name} ==="
    )

    summary_rows = []
    for file_key in split["test"]:
        df_raw = load_csv(config.DATA_RAW_DIR / file_key, is_anomaly_free=False)
        res = replay_dataframe(df_raw, pipeline, apply_clean=True)

        y = res["true_label"].to_numpy(dtype=int)
        alerts = res["alert"].to_numpy(dtype=bool)
        scores = res["score"].to_numpy(dtype=np.float64)

        anom_indices = np.where(y == 1)[0]
        first_anom_idx = int(anom_indices[0]) if len(anom_indices) > 0 else None

        if first_anom_idx is not None:
            post_anom_alerts = np.where(alerts & (np.arange(len(alerts)) >= first_anom_idx))[0]
            first_alert_idx = int(post_anom_alerts[0]) if len(post_anom_alerts) > 0 else None
        else:
            any_alerts = np.where(alerts)[0]
            first_alert_idx = int(any_alerts[0]) if len(any_alerts) > 0 else None

        if first_anom_idx is not None and first_alert_idx is not None:
            delay_s: float | str = round(
                (first_alert_idx - first_anom_idx) / float(config.SAMPLE_RATE_HZ), 2
            )
            first_alert_str: int | str = first_alert_idx
        else:
            delay_s = "missed"
            first_alert_str = "missed"

        pct_anom_alarm = (
            round(float(100.0 * np.mean(alerts[y == 1])), 2)
            if len(anom_indices) > 0
            else 0.0
        )
        fa_episodes = count_false_alarm_episodes(alerts, y)

        summary_rows.append(
            {
                "file": file_key,
                "rows": int(len(res)),
                "anomaly_rows": int(len(anom_indices)),
                "first_anomaly_index": first_anom_idx if first_anom_idx is not None else "none",
                "first_alert_index": first_alert_str,
                "detection_delay_s": delay_s,
                "pct_anomaly_alarm_active": pct_anom_alarm,
                "false_alarm_episodes": fa_episodes,
            }
        )

        plot_name = file_key.replace("/", "_") + ".png"
        plot_replay(
            title=f"Holdout Replay ({profile}): {file_key}",
            scores=scores,
            alerts=alerts,
            true_labels=y,
            out_path=out_dir / plot_name,
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"Saved holdout summary and PNGs to {out_dir.as_posix()}")
    return summary_df


def main() -> None:
    """CLI entry point for holdout replay."""
    args = parse_args()
    run_holdout(args.profile)


if __name__ == "__main__":
    main()
