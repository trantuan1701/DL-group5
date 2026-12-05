"""Predict five temperatures with Ridge regression on a flattened input."""

import sys
from pathlib import Path
from tempfile import mkdtemp

import tensorflow as tf
from tensorflow.keras import Model, layers

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.task2.data import load_aligned_weather
from src.task2.evaluate import save_forecast


DATA_DIR = ROOT / "data/task2"
RESULTS_DIR = ROOT / "results/task2/ridge"
INPUT_LENGTH = 144
HORIZON = 5
ALPHA = 1e-4
BATCH_SIZE = 256
DEVICE = "/CPU:0"


def build_model(x_train, y_train):
    x = tf.constant(x_train.reshape(len(x_train), -1), dtype=tf.float64)
    y = tf.constant(y_train.reshape(len(y_train), HORIZON), dtype=tf.float64)
    x_mean, y_mean = tf.reduce_mean(x, axis=0), tf.reduce_mean(y, axis=0)
    x, y = x - x_mean, y - y_mean
    gram = tf.matmul(x, x, transpose_a=True) / len(x_train)
    cross = tf.matmul(x, y, transpose_a=True) / len(x_train)
    penalty = ALPHA * tf.eye(gram.shape[0], dtype=tf.float64)
    weights = tf.linalg.cholesky_solve(tf.linalg.cholesky(gram + penalty), cross)
    bias = y_mean - tf.squeeze(tf.matmul(x_mean[None, :], weights), axis=0)

    inputs = layers.Input(shape=x_train.shape[1:], dtype="float64")
    flattened = layers.Flatten(dtype="float64")(inputs)
    dense = layers.Dense(HORIZON, dtype="float64")
    outputs = layers.Reshape((HORIZON, 1), dtype="float64")(dense(flattened))
    dense.set_weights([weights.numpy(), bias.numpy()])
    return Model(inputs, outputs, name="ridge")


def main():
    datasets, stats = load_aligned_weather(
        DATA_DIR, INPUT_LENGTH, HORIZON, splits=("train", "test")
    )
    x_train, y_train = datasets["train"]
    x_test, y_test = datasets["test"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix="run_", dir=RESULTS_DIR))
    with tf.device(DEVICE):
        model = build_model(x_train, y_train)
        model.save(output_dir / "model.keras")
        predicted = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)

    save_forecast(output_dir, y_test, predicted, stats)
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
