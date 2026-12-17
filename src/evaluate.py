"""Test-set evaluation comparing the autoencoder ensemble against Isolation Forest."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from tensorflow import keras

from src import config
from src.data_loader import load_anomaly_free, load_labeled_files, load_split
from src.model import ensemble_error
from src.preprocessing import Preprocessor, clean
from src.scoring import alarm_state, calibrate, error_to_score, load_thresholds


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate autoencoder ensemble and IsolationForest baseline on test files."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=config.PROFILE,
        choices=sorted(config.PROFILES),
        help="Feature profile to evaluate (default: %(default)s).",
    )
    return parser.parse_args()


def count_false_alarm_starts(alarm: np.ndarray, y_true: np.ndarray) -> int:
    """Count alarm episodes that start while the true label is normal (0)."""
    alarm_b = np.asarray(alarm, dtype=bool)
    y_arr = np.asarray(y_true, dtype=int)
    starts = alarm_b & np.concatenate(([True], ~alarm_b[:-1]))
    return int(np.sum(starts & (y_arr == 0)))


def compute_metrics(
    model_name: str,
    y_true: np.ndarray,
    raw_error: np.ndarray,
    alarm: np.ndarray,
    false_alarm_starts: int,
) -> dict[str, float | int | str]:
    """Compute aggregate classification, ROC-AUC, and false-alarm metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    alarm_arr = np.asarray(alarm, dtype=bool)
    normal_rows = int(np.sum(y_arr == 0))
    normal_hours = normal_rows / (float(config.SAMPLE_RATE_HZ) * 3600.0)
    auc = (
        float(roc_auc_score(y_arr, raw_error))
        if len(np.unique(y_arr)) > 1
        else float("nan")
    )
    return {
        "model": model_name,
        "precision": float(precision_score(y_arr, alarm_arr, zero_division=0)),
        "recall": float(recall_score(y_arr, alarm_arr, zero_division=0)),
        "f1": float(f1_score(y_arr, alarm_arr, zero_division=0)),
        "roc_auc": auc,
        "false_alarm_episodes": int(false_alarm_starts),
        "normal_rows": normal_rows,
        "normal_hours": normal_hours,
    }


def plot_test_file(
    file_key: str,
    scores: np.ndarray,
    y_true: np.ndarray,
    alarm: np.ndarray,
    out_path: Path,
) -> None:
    """Plot anomaly score with shaded bands alongside true anomaly and alarm bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(scores))

    fig, (ax_score, ax_bars) = plt.subplots(
        2,
        1,
        figsize=(12, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [4.0, 1.0], "hspace": 0.12},
    )

    # Shaded risk bands
    ax_score.axhspan(0, 30, color="#2ecc71", alpha=0.14, label="Normal (0-30)")
    ax_score.axhspan(30, 70, color="#f39c12", alpha=0.16, label="Warning (31-70)")
    ax_score.axhspan(70, 100, color="#e74c3c", alpha=0.14, label="Anomaly (71-100)")
    ax_score.axhline(30, color="#27ae60", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_score.axhline(70, color="#c0392b", linestyle="--", linewidth=0.8, alpha=0.7)

    ax_score.plot(x, scores, color="#1f4e79", linewidth=1.2, label="Anomaly Score (%)")
    ax_score.set_ylim(0, 102)
    ax_score.set_ylabel("Score (%)")
    ax_score.set_title(f"Test Stream: {file_key}")
    ax_score.legend(loc="upper left", ncol=4, fontsize=8, framealpha=0.9)
    ax_score.grid(axis="x", linestyle=":", alpha=0.4)

    # Horizontal indicator bars for True Anomaly and Alarm Active
    ax_bars.fill_between(
        x,
        0.55,
        0.95,
        where=(y_true == 1),
        step="mid",
        color="#c0392b",
        alpha=0.85,
    )
    ax_bars.fill_between(
        x,
        0.05,
        0.45,
        where=alarm,
        step="mid",
        color="#2980b9",
        alpha=0.85,
    )
    ax_bars.set_ylim(0, 1)
    ax_bars.set_yticks([0.25, 0.75])
    ax_bars.set_yticklabels(["Alarm", "True Anomaly"], fontsize=9)
    ax_bars.set_xlabel("Reading Index (1 Hz)")
    ax_bars.grid(axis="x", linestyle=":", alpha=0.4)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Evaluate trained autoencoder ensemble and IsolationForest baseline on test split."""
    args = parse_args()
    profile = args.profile
    features = config.get_features(profile)
    models_dir = config.get_models_dir(profile)
    results_dir = config.get_results_dir(profile)
    figures_dir = config.get_figures_dir(profile)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Evaluating Profile: {profile} ({len(features)} features) ===")

    split = load_split(models_dir / "split.json")
    preproc = Preprocessor.load(models_dir / "preproc.json")
    ae_thresholds = load_thresholds(models_dir / "thresholds.json")

    models = [
        keras.models.load_model(models_dir / f"ae_{i}.keras")
        for i in range(config.N_MODELS)
    ]

    # Load and clean raw files identically to training
    af_clean, _ = clean(load_anomaly_free(), features=features)
    labeled_clean = {
        k: clean(df, features=features)[0] for k, df in load_labeled_files().items()
    }

    # Build baseline IsolationForest on the exact same training normal & val normal rows
    train_normal_df = pd.concat(
        [af_clean]
        + [labeled_clean[k][labeled_clean[k]["anomaly"] == 0] for k in split["train"]],
        ignore_index=True,
    )
    val_normal_df = pd.concat(
        [labeled_clean[k][labeled_clean[k]["anomaly"] == 0] for k in split["val"]],
        ignore_index=True,
    )
    X_train_normal = preproc.transform(train_normal_df)
    X_val_normal = preproc.transform(val_normal_df)

    iso_forest = IsolationForest(
        n_estimators=config.IF_N_ESTIMATORS,
        random_state=config.SEED,
    )
    iso_forest.fit(X_train_normal)
    val_if_errors = -iso_forest.score_samples(X_val_normal)
    if_thresholds = calibrate(val_if_errors)

    # Evaluate per test file
    ae_y_all, ae_err_all, ae_alarm_all = [], [], []
    if_err_all, if_alarm_all = [], []
    ae_fa_total = 0
    if_fa_total = 0
    per_file_rows = []

    for file_key in split["test"]:
        df_test = labeled_clean[file_key]
        X_test = preproc.transform(df_test)
        y_test = df_test["anomaly"].to_numpy(dtype=int)

        # Autoencoder ensemble
        ae_err = ensemble_error(models, X_test)
        ae_scores = error_to_score(
            ae_err,
            ae_thresholds["t_low"],
            ae_thresholds["t_high"],
            ae_thresholds["t_max"],
        )
        ae_flags = ae_scores > 70.0
        ae_alarm = alarm_state(ae_flags, k=config.K_CONSECUTIVE)
        ae_fa = count_false_alarm_starts(ae_alarm, y_test)
        ae_fa_total += ae_fa

        # Isolation Forest baseline
        if_err = -iso_forest.score_samples(X_test)
        if_scores = error_to_score(
            if_err,
            if_thresholds["t_low"],
            if_thresholds["t_high"],
            if_thresholds["t_max"],
        )
        if_flags = if_scores > 70.0
        if_alarm = alarm_state(if_flags, k=config.K_CONSECUTIVE)
        if_fa = count_false_alarm_starts(if_alarm, y_test)
        if_fa_total += if_fa

        anom_mask = y_test == 1
        n_anom = int(np.sum(anom_mask))
        ae_pct_anom = (
            float(100.0 * np.mean(ae_alarm[anom_mask])) if n_anom > 0 else 0.0
        )
        if_pct_anom = (
            float(100.0 * np.mean(if_alarm[anom_mask])) if n_anom > 0 else 0.0
        )

        per_file_rows.append(
            {
                "file": file_key,
                "rows": int(len(df_test)),
                "anomaly_rows": n_anom,
                "pct_anomaly_alarm_active": round(ae_pct_anom, 2),
                "false_alarm_starts": ae_fa,
                "if_pct_anomaly_alarm_active": round(if_pct_anom, 2),
                "if_false_alarm_starts": if_fa,
            }
        )

        plot_name = file_key.replace("/", "_") + ".png"
        plot_test_file(
            file_key=file_key,
            scores=ae_scores,
            y_true=y_test,
            alarm=ae_alarm,
            out_path=figures_dir / plot_name,
        )

        ae_y_all.append(y_test)
        ae_err_all.append(ae_err)
        ae_alarm_all.append(ae_alarm)
        if_err_all.append(if_err)
        if_alarm_all.append(if_alarm)

    y_concat = np.concatenate(ae_y_all)
    ae_metrics = compute_metrics(
        "AutoencoderEnsemble",
        y_concat,
        np.concatenate(ae_err_all),
        np.concatenate(ae_alarm_all),
        ae_fa_total,
    )
    if_metrics = compute_metrics(
        "IsolationForest",
        y_concat,
        np.concatenate(if_err_all),
        np.concatenate(if_alarm_all),
        if_fa_total,
    )

    metrics_df = pd.DataFrame([ae_metrics, if_metrics])
    per_file_df = pd.DataFrame(per_file_rows)

    metrics_df.to_csv(results_dir / "metrics.csv", index=False)
    per_file_df.to_csv(results_dir / "per_file.csv", index=False)

    print("\n--- Overall Test Metrics ---")
    print(metrics_df.to_string(index=False))
    print("\n--- Per-Test-File Breakdown ---")
    print(per_file_df.to_string(index=False))
    print(
        f"\nSaved metrics.csv, per_file.csv, and {len(split['test'])} PNGs to "
        f"{results_dir.as_posix()}"
    )


if __name__ == "__main__":
    main()
