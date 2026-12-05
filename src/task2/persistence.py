"""Repeat the last observed temperature for all five forecast steps."""

import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.task2.data import load_aligned_weather
from src.task2.evaluate import save_forecast


DATA_DIR = ROOT / "data/task2"
RESULTS_DIR = ROOT / "results/task2/persistence"
HORIZON = 5


def main():
    datasets, stats = load_aligned_weather(DATA_DIR, 1, HORIZON, splits=("test",))
    x_test, y_test = datasets["test"]
    latest = x_test[:, -1, stats["target_column"]]
    predicted = np.repeat(latest[:, None, None], HORIZON, axis=1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix="run_", dir=RESULTS_DIR))
    save_forecast(output_dir, y_test, predicted, stats)
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
