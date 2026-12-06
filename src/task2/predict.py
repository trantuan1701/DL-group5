from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model

from data import load_aligned_weather

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "lstm_attention"
SEED = 42
INPUT_LENGTH = 144
HORIZON = 5
DATA_DIR = ROOT / "data/task2"
RUN_DIR = ROOT / "results/task2" / MODEL_NAME / f"seed{SEED}"
MODEL_PATH = RUN_DIR / "model.keras"
WINDOW_INDEX = -1


datasets, stats = load_aligned_weather(
    DATA_DIR,
    INPUT_LENGTH,
    HORIZON,
    splits=("test",),
)
x_test, y_test = datasets["test"]

model = load_model(MODEL_PATH, compile=False)
model.jit_compile = False

window_index = WINDOW_INDEX if WINDOW_INDEX >= 0 else len(x_test) + WINDOW_INDEX
x = x_test[window_index:window_index + 1]
prediction = model.predict(x, verbose=0)[0, :, 0]
actual = y_test[window_index, :, 0]

prediction_c = prediction * stats["std"] + stats["mean"]
actual_c = actual * stats["std"] + stats["mean"]
last_temperature = x[0, -1, stats["target_column"]] * stats["std"] + stats["mean"]

if not np.isfinite(prediction_c).all():
    raise ValueError("Non-finite temperature prediction")

print("Model:", MODEL_PATH)
print("Window:", window_index)
print(f"Last observed temperature: {last_temperature:.2f} °C")
print("Predicted:", np.round(prediction_c, 2), "°C")
print("Actual:   ", np.round(actual_c, 2), "°C")

steps = np.arange(1, HORIZON + 1)
plt.plot(steps, actual_c, "o-", label="Actual")
plt.plot(steps, prediction_c, "o-", label="Predicted")
plt.xlabel("Forecast step")
plt.ylabel("Temperature (°C)")
plt.title("Task 2 temperature forecast")
plt.xticks(steps)
plt.legend()
plt.tight_layout()
plt.show()

