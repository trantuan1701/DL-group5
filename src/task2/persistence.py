import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_aligned_weather

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/task2"
RESULTS_DIR = ROOT / "results/task2/persistence"
INPUT_LENGTH = 1
HORIZON = 5
SEED = 42

# load and prepare the dataset
datasets, stats = load_aligned_weather(DATA_DIR, INPUT_LENGTH, HORIZON, splits=("test",))
x_test, y_test = datasets["test"]

# make a persistence prediction
latest = x_test[:, -1:, stats["target_column"]]
predicted = np.repeat(latest[:, :, None], HORIZON, axis=1)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
output_dir = RESULTS_DIR / f"seed{SEED}"
output_dir.mkdir(parents=True, exist_ok=True)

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
