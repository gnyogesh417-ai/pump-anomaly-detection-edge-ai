"""Training and threshold calibration script for the pump autoencoder ensemble."""

import argparse

import numpy as np
import pandas as pd
from tensorflow import keras

from src import config
from src.data_loader import (
    create_file_split,
    load_anomaly_free,
    load_labeled_files,
    save_split,
)
from src.model import build_autoencoder, ensemble_error
from src.preprocessing import Preprocessor, clean
from src.scoring import calibrate


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train the autoencoder ensemble and calibrate scoring thresholds."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=config.PROFILE,
        choices=sorted(config.PROFILES),
        help="Feature profile to train (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    """Run data cleaning, splitting, training, and validation calibration."""
    args = parse_args()
    profile = args.profile
    features = config.get_features(profile)
    models_dir = config.get_models_dir(profile)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Training Profile: {profile} ({len(features)} features: {features}) ===")

    # 1. Load and clean anomaly-free recording
    af_raw = load_anomaly_free()
    af_clean, af_removed = clean(af_raw, features=features)
    print(
        f"Cleaning anomaly-free.csv: raw={len(af_raw)}, "
        f"removed={af_removed}, kept={len(af_clean)}"
    )

    # 2. Load and clean labeled files
    labeled_raw = load_labeled_files()
    labeled_clean: dict[str, pd.DataFrame] = {}
    total_labeled_removed = 0
    for key, df in labeled_raw.items():
        cleaned_df, n_rem = clean(df, features=features)
        labeled_clean[key] = cleaned_df
        total_labeled_removed += n_rem
    print(
        f"Cleaning labeled files ({len(labeled_clean)} files): "
        f"removed={total_labeled_removed} rows total"
    )

    # 3. Deterministic file-level split (12 train / 4 val / 4 test)
    split = create_file_split(list(labeled_clean.keys()), seed=config.SEED)
    save_split(split, models_dir / "split.json")
    print(f"Files per split -> train: {len(split['train'])}, val: {len(split['val'])}, test: {len(split['test'])}")
    print(f"  train files: {split['train']}")
    print(f"  val files:   {split['val']}")
    print(f"  test files:  {split['test']}")

    # 4. Collect normal rows per split
    train_labeled_normal = [
        labeled_clean[k][labeled_clean[k]["anomaly"] == 0] for k in split["train"]
    ]
    train_normal_df = pd.concat([af_clean] + train_labeled_normal, ignore_index=True)

    val_normal_df = pd.concat(
        [labeled_clean[k][labeled_clean[k]["anomaly"] == 0] for k in split["val"]],
        ignore_index=True,
    )
    test_normal_rows = sum(
        int((labeled_clean[k]["anomaly"] == 0).sum()) for k in split["test"]
    )
    train_labeled_normal_rows = sum(len(df) for df in train_labeled_normal)
    print(
        f"Normal rows per split -> "
        f"train: {len(train_normal_df)} (anomaly-free={len(af_clean)} + labeled_train={train_labeled_normal_rows}), "
        f"val: {len(val_normal_df)}, test: {test_normal_rows}"
    )

    # 5. Fit Preprocessor on training normal rows only and save
    preproc = Preprocessor()
    X_train_all = preproc.fit_transform(train_normal_df, features=features)
    preproc.save(models_dir / "preproc.json")

    # 6. Hold out 10% of training normal rows (random, seeded) for early stopping
    rng = np.random.default_rng(config.SEED)
    perm = rng.permutation(len(X_train_all))
    n_es = max(1, int(round(len(X_train_all) * config.EARLY_STOPPING_VAL_FRAC)))
    es_idx = perm[:n_es]
    fit_idx = perm[n_es:]
    X_fit = X_train_all[fit_idx]
    X_es = X_train_all[es_idx]
    print(f"Training split: fit_rows={len(X_fit)}, early_stop_rows={len(X_es)}")

    # 7. Train N_MODELS autoencoders
    models: list[keras.Model] = []
    for i in range(config.N_MODELS):
        seed = config.SEED + i
        ae = build_autoencoder(n_features=len(features), seed=seed, name=f"ae_{i}")
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.PATIENCE,
            restore_best_weights=True,
        )
        history = ae.fit(
            X_fit,
            X_fit,
            validation_data=(X_es, X_es),
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            callbacks=[early_stop],
            verbose=0,
        )
        epochs_run = len(history.history["loss"])
        best_val_loss = float(min(history.history["val_loss"]))
        save_path = models_dir / f"ae_{i}.keras"
        ae.save(save_path)
        models.append(ae)
        print(
            f"  ae_{i} (seed={seed}): epochs={epochs_run:>3}, "
            f"best_val_loss={best_val_loss:.6f} -> saved {save_path.as_posix()}"
        )

    # 8. Calibrate thresholds on validation normal rows only
    X_val_normal = preproc.transform(val_normal_df)
    val_errors = ensemble_error(models, X_val_normal)
    thresholds = calibrate(val_errors, save_path=models_dir / "thresholds.json")
    print(
        "Calibrated thresholds (validation normal rows): "
        f"t_low={thresholds['t_low']:.6f}, "
        f"t_high={thresholds['t_high']:.6f}, "
        f"t_max={thresholds['t_max']:.6f}"
    )


if __name__ == "__main__":
    main()
