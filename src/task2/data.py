import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np
import pandas as pd


WEATHER_REVISION = "65fe2e6b3cb225fc1ef9aa7120f2a70c08e6c572"
SPLIT_FILES = {"train": "train.parquet", "validation": "val.parquet", "test": "test.parquet"}
ALIGN_WINDOW = 144


def download_weather(data_dir, filenames):
    missing = [filename for filename in filenames if not (data_dir / filename).exists()]
    if not missing:
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/ts-arena/weather/resolve/{WEATHER_REVISION}"
    with TemporaryDirectory(dir=data_dir) as directory:
        for filename in missing:
            partial = Path(directory) / filename
            urlretrieve(f"{url}/{filename}", partial)
            partial.replace(data_dir / filename)


def split_sequences(data, n_steps, n_pred, pred_col):
    X, y = [], []
    for i in range(len(data) - n_steps - n_pred + 1):
        end_ix = i + n_steps
        X.append(data[i:end_ix])
        y.append(data[end_ix : end_ix + n_pred, pred_col : pred_col + 1])
    return np.asarray(X), np.asarray(y)


def load_aligned_weather(data_dir, n_steps, n_pred, splits=("train", "validation", "test")):
    if n_steps > ALIGN_WINDOW:
        raise ValueError(f"Input length must be at most {ALIGN_WINDOW} for aligned scoring")

    filenames = [SPLIT_FILES[split] for split in splits]
    download_weather(data_dir, ["scaler_params.json", *filenames])
    scaler = json.loads((data_dir / "scaler_params.json").read_text())
    features = scaler["feature_names"]
    pred_col = features.index("T (degC)")
    # Start each lookback so its first forecast has the same target time.
    start = ALIGN_WINDOW - n_steps
    datasets = {}
    for split, filename in zip(splits, filenames):
        rows = pd.read_parquet(data_dir / filename, columns=features)
        data = rows.iloc[start:].to_numpy()
        datasets[split] = split_sequences(data, n_steps, n_pred, pred_col)
    stats = {
        "mean": scaler["mean"][pred_col],
        "std": scaler["std"][pred_col],
        "target_column": pred_col,
    }
    return datasets, stats
