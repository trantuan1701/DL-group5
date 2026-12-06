import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model, layers

from data import load_aligned_weather

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/task2"
RESULTS_DIR = ROOT / "results/task2/lstm_attention"
INPUT_LENGTH = 144
HORIZON = 5
HIDDEN_SIZE = 64
SEED = 42
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DEVICE = None
ATTENTION_HEADS = 4
KEY_DIM = 16

# load and prepare the dataset
datasets, stats = load_aligned_weather(DATA_DIR, INPUT_LENGTH, HORIZON)
x_train, y_train = datasets["train"]
x_val, y_val = datasets["validation"]
x_test, y_test = datasets["test"]
target_column = stats["target_column"]

# define the model
inputs = layers.Input(shape=(x_train.shape[1], x_train.shape[2]))
encoded, hidden, _ = layers.LSTM(HIDDEN_SIZE, return_sequences=True, return_state=True)(inputs)
decoder_input = layers.RepeatVector(HORIZON)(hidden)
decoded = layers.LSTM(HIDDEN_SIZE, return_sequences=True)(decoder_input)
attended = layers.MultiHeadAttention(num_heads=ATTENTION_HEADS, key_dim=KEY_DIM)(decoded, encoded)
latest = inputs[:, -1:, target_column:target_column + 1]
recent = inputs[:, -7:-1, target_column:target_column + 1]
offsets = layers.Flatten()(recent - latest)
context = layers.RepeatVector(HORIZON)(offsets)
decoded = layers.Concatenate()([decoded, attended, context])
change = layers.TimeDistributed(layers.Dense(1))(decoded)
outputs = layers.Add()([latest, change])
model = Model(inputs=inputs, outputs=outputs, name="lstm_attention")
model.summary()

# compile and fit the model
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(
    x_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,
    validation_data=(x_val, y_val),
)

# make a prediction
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
output_dir = RESULTS_DIR / f"seed{SEED}"
output_dir.mkdir(parents=True, exist_ok=True)
predicted = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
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
