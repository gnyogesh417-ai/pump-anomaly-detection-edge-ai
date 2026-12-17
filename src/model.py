"""Autoencoder architecture, ensemble error computation, and TFLite-ready graph."""

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src import config


def build_autoencoder(n_features: int, seed: int, name: str) -> keras.Model:
    """Build and compile a compact MLP autoencoder for tabular pump sensor readings."""
    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(n_features,), name=f"{name}_input")
    x = keras.layers.Dense(8, activation="relu", name=f"{name}_enc1")(inputs)
    x = keras.layers.Dense(2, activation="relu", name=f"{name}_bottleneck")(x)
    x = keras.layers.Dense(8, activation="relu", name=f"{name}_dec1")(x)
    outputs = keras.layers.Dense(
        n_features, activation="linear", name=f"{name}_output"
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="mse",
    )
    return model


def ensemble_error(models: list[keras.Model], X: np.ndarray) -> np.ndarray:
    """Compute per-row MSE reconstruction error averaged across all ensemble models."""
    X_arr = np.asarray(X, dtype=np.float32)
    per_model_errors = []
    for model in models:
        recon = model.predict(X_arr, batch_size=256, verbose=0)
        mse = np.mean(np.square(X_arr - recon), axis=1)
        per_model_errors.append(mse)
    return np.mean(per_model_errors, axis=0)


def build_ensemble_graph(models: list[keras.Model], n_features: int) -> keras.Model:
    """Build one TFLite-friendly Keras graph mapping input row -> mean ensemble MSE."""
    if not models:
        raise ValueError("models list must not be empty.")

    inputs = keras.Input(shape=(n_features,), name="sensor_input")
    mse_outputs = []
    mean_weights = np.full((n_features, 1), 1.0 / float(n_features), dtype=np.float32)

    for idx, model in enumerate(models):
        model.trainable = False
        recon = model(inputs)
        diff = keras.layers.Subtract(name=f"diff_{idx}")([inputs, recon])
        sq = keras.layers.Multiply(name=f"sq_{idx}")([diff, diff])
        mean_dense = keras.layers.Dense(
            1,
            use_bias=False,
            trainable=False,
            name=f"mse_{idx}",
        )
        mse = mean_dense(sq)
        mean_dense.set_weights([mean_weights])
        mse_outputs.append(mse)

    if len(mse_outputs) == 1:
        ensemble_mse = mse_outputs[0]
    else:
        ensemble_mse = keras.layers.Average(name="ensemble_mse")(mse_outputs)

    return keras.Model(
        inputs=inputs, outputs=ensemble_mse, name="pump_anomaly_ensemble"
    )
