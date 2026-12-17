"""Real-time single-reading stream simulator over a test SKAB recording."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src import config
from src.data_loader import load_csv, load_split
from src.preprocessing import Preprocessor, clean
from src.scoring import StreamingDetector, load_thresholds


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Replay a test CSV one reading at a time with live anomaly scoring."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=config.PROFILE,
        choices=sorted(config.PROFILES),
        help="Feature profile to simulate (default: %(default)s).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Test file name relative to data/raw/SKAB (e.g. valve1/0.csv). Defaults to first test file.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to pause between readings (default: 0).",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=25,
        help="Print every Nth reading; always prints band changes (default: 25).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Starting row index after cleaning (default: 0).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Maximum number of rows to replay (default: all remaining rows).",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Optional output CSV path to log every reading.",
    )
    return parser.parse_args()


def resolve_test_file(file_arg: str | None, split: dict[str, list[str]]) -> str:
    """Resolve the requested test file path key against data/raw/SKAB."""
    if file_arg is None:
        return split["test"][0]
    normalized = file_arg.replace("\\", "/")
    if (config.DATA_RAW_DIR / normalized).exists():
        return normalized
    for candidate in split["test"]:
        if candidate.endswith("/" + normalized) or candidate == normalized:
            return candidate
    raise FileNotFoundError(
        f"Test file '{file_arg}' not found under {config.DATA_RAW_DIR.as_posix()}."
    )


def main() -> None:
    """Replay readings one by one using TFLite (if available) or Keras ensemble."""
    args = parse_args()
    profile = args.profile
    features = config.get_features(profile)
    models_dir = config.get_models_dir(profile)

    split = load_split(models_dir / "split.json")
    preproc = Preprocessor.load(models_dir / "preproc.json")
    thresholds = load_thresholds(models_dir / "thresholds.json")
    file_key = resolve_test_file(args.file, split)

    df_raw = load_csv(config.DATA_RAW_DIR / file_key, is_anomaly_free=False)
    df_clean, n_removed = clean(df_raw, features=features)

    end_idx = len(df_clean) if args.rows is None else min(len(df_clean), args.start + args.rows)
    df_slice = df_clean.iloc[args.start : end_idx].reset_index(drop=True)
    X_stream = preproc.transform(df_slice)
    y_stream = df_slice["anomaly"].to_numpy(dtype=int)

    tflite_path = models_dir / "pump_ensemble.tflite"
    if tflite_path.exists():
        backend = f"TFLite ({tflite_path.as_posix()})"
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_idx = interpreter.get_input_details()[0]["index"]
        out_idx = interpreter.get_output_details()[0]["index"]

        def infer_one(row: np.ndarray) -> float:
            interpreter.set_tensor(in_idx, row)
            interpreter.invoke()
            return float(np.squeeze(interpreter.get_tensor(out_idx)))
    else:
        backend = "Keras ensemble"
        keras_models = [
            keras.models.load_model(models_dir / f"ae_{i}.keras")
            for i in range(config.N_MODELS)
        ]

        def infer_one(row: np.ndarray) -> float:
            mses = []
            for m in keras_models:
                recon = m(row, training=False).numpy()
                mses.append(float(np.mean(np.square(row - recon))))
            return float(np.mean(mses))

    detector = StreamingDetector(
        t_low=thresholds["t_low"],
        t_high=thresholds["t_high"],
        t_max=thresholds["t_max"],
        k_consecutive=config.K_CONSECUTIVE,
    )

    print(
        f"=== Stream Simulation | profile={profile} | file={file_key} | "
        f"backend={backend} | rows={len(X_stream)} (cleaned_out={n_removed}) ==="
    )

    band_counts = {"Normal": 0, "Warning": 0, "Anomaly": 0}
    prev_band: str | None = None
    prev_alert = False

    log_file = None
    csv_writer = None
    if args.log is not None:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        csv_writer.writerow(["index", "score", "band", "alert", "true_label"])

    try:
        for i in range(len(X_stream)):
            global_idx = args.start + i
            row = X_stream[i : i + 1]
            err = infer_one(row)
            score, band, alert = detector.update(err)
            true_label = int(y_stream[i])
            band_counts[band] += 1

            if csv_writer is not None:
                csv_writer.writerow([global_idx, f"{score:.4f}", band, int(alert), true_label])

            band_changed = prev_band is not None and band != prev_band
            if (args.every > 0 and i % args.every == 0) or band_changed or (i == 0):
                tag = " [BAND CHANGE]" if band_changed else ""
                print(
                    f"[{global_idx:>4}] score={score:6.2f}% | band={band:<7} | "
                    f"true={true_label}{tag}"
                )

            if alert and not prev_alert:
                print(
                    f"*** ALERT STARTED at idx={global_idx}: "
                    f"score={score:.2f}%, {config.K_CONSECUTIVE} consecutive Anomaly readings "
                    f"(true_label={true_label}) ***"
                )

            prev_band = band
            prev_alert = alert

            if args.delay > 0.0:
                time.sleep(args.delay)
    finally:
        if log_file is not None:
            log_file.close()

    print("\n--- Band Summary ---")
    for b_name in ("Normal", "Warning", "Anomaly"):
        print(f"  {b_name:<8}: {band_counts[b_name]}")
    if args.log is not None:
        print(f"Saved stream log to {args.log}")


if __name__ == "__main__":
    main()
