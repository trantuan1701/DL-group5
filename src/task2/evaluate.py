import json

import numpy as np
import pandas as pd

from src.common.metrics import forecast_metrics


def save_forecast(output_dir, actual, predicted, stats):
    actual = actual * stats["std"] + stats["mean"]
    predicted = predicted * stats["std"] + stats["mean"]
    scores = forecast_metrics(actual, predicted)
    horizon = actual.shape[1]

    (output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    pd.DataFrame({
        "window": np.repeat(np.arange(len(actual)), horizon),
        "step": np.tile(np.arange(1, horizon + 1), len(actual)),
        "actual_c": actual.ravel(),
        "predicted_c": predicted.ravel(),
    }).to_csv(output_dir / "predictions.csv", index=False)
    print(f"Test RMSE: {scores['overall']['rmse']:.4f} °C")
