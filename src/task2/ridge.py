import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model, layers

from data import load_aligned_weather

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/task2"
RESULTS_DIR = ROOT / "results/task2/ridge"
INPUT_LENGTH = 144
HORIZON = 5
ALPHA = 1e-4
BATCH_SIZE = 256
SEED = 42

# load and prepare the dataset
datasets, stats = load_aligned_weather(DATA_DIR, INPUT_LENGTH, HORIZON, splits=("train", "test"))
x_train, y_train = datasets["train"]
x_test, y_test = datasets["test"]

# calculate the Ridge weights
x = tf.constant(x_train.reshape(len(x_train), -1), dtype=tf.float64)
y = tf.constant(y_train.reshape(len(y_train), HORIZON), dtype=tf.float64)
x_mean, y_mean = tf.reduce_mean(x, axis=0), tf.reduce_mean(y, axis=0)
x, y = x - x_mean, y - y_mean
gram = tf.matmul(x, x, transpose_a=True) / len(x_train)
cross = tf.matmul(x, y, transpose_a=True) / len(x_train)
penalty = ALPHA * tf.eye(gram.shape[0], dtype=tf.float64)
weights = tf.linalg.cholesky_solve(tf.linalg.cholesky(gram + penalty), cross)
bias = y_mean - tf.squeeze(tf.matmul(x_mean[None, :], weights), axis=0)

# define the model
inputs = layers.Input(shape=x_train.shape[1:], dtype="float64")
flattened = layers.Flatten(dtype="float64")(inputs)
dense = layers.Dense(HORIZON, dtype="float64")
outputs = layers.Reshape((HORIZON, 1), dtype="float64")(dense(flattened))
model = Model(inputs, outputs, name="ridge")
dense.set_weights([weights.numpy(), bias.numpy()])
model.summary()

# make a prediction
predicted = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
output_dir = RESULTS_DIR / f"seed{SEED}"
output_dir.mkdir(parents=True, exist_ok=True)
model.save(output_dir / "model.keras")

# calculate metrics
actual = y_test * stats["std"] + stats["mean"]
predicted = predicted * stats["std"] + stats["mean"]
error = predicted - actual
variance = np.sum((actual.reshape(-1) - actual.mean()) ** 2)
score = float(1 - np.sum(error.reshape(-1) ** 2) / variance) if variance > 0 else None
scores = {"overall": {
    "r2": score,
    "nse": score,
    "mae": float(np.mean(np.abs(error))),
    "rmse": float(np.sqrt(np.mean(error ** 2))),
}}
for step in range(HORIZON):
    true_step = actual[:, step]
    pred_step = predicted[:, step]
    step_error = pred_step - true_step
    step_variance = np.sum((true_step - true_step.mean()) ** 2)
    step_score = float(1 - np.sum(step_error ** 2) / step_variance) if step_variance > 0 else None
    scores[f"step_{step + 1}"] = {
        "r2": step_score,
        "nse": step_score,
        "mae": float(np.mean(np.abs(step_error))),
        "rmse": float(np.sqrt(np.mean(step_error ** 2))),
    }
(output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
pd.DataFrame({
    "window": np.repeat(np.arange(len(actual)), HORIZON),
    "step": np.tile(np.arange(1, HORIZON + 1), len(actual)),
    "actual_c": actual.ravel(),
    "predicted_c": predicted.ravel(),
}).to_csv(output_dir / "predictions.csv", index=False)
print(f"Test RMSE: {scores['overall']['rmse']:.4f} °C")
print(f"Results: {output_dir}")
