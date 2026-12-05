import json

import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.models import load_model

from src.task3 import cnn_lstm


def test_standalone_script_trains_and_scores_all_splits(monkeypatch, tmp_path):
    records = {}
    rng = np.random.default_rng(0)
    for split, labels in {
        "train": ["1", "23", "045", "7"],
        "validation": ["12", "3"],
        "test": ["77", "05"],
    }.items():
        split_dir = tmp_path / split
        split_dir.mkdir()
        records[split] = []
        for label in labels:
            image = split_dir / f"{label}.png"
            Image.fromarray(rng.integers(0, 255, (30, 60, 3), dtype=np.uint8)).save(image)
            records[split].append({"path": image, "bbox": (0, 0, 60, 30), "label": label})

    results = tmp_path / "results"
    monkeypatch.setattr(cnn_lstm, "load_svhn", lambda *_args, **_kwargs: (records, 3))
    monkeypatch.setattr(cnn_lstm, "RESULTS_DIR", results)
    monkeypatch.setattr(cnn_lstm, "EPOCHS", 1)
    monkeypatch.setattr(cnn_lstm, "BATCH_SIZE", 2)
    monkeypatch.setattr(cnn_lstm, "DEVICE", "/CPU:0")
    cnn_lstm.main()

    (run,) = results.iterdir()
    assert load_model(run / "model.keras", compile=False).output_shape == (None, 4, 13)
    scores = json.loads((run / "metrics.json").read_text())
    assert scores.keys() == records.keys()
    required_metrics = {"exact_sequence_accuracy", "cer", "digit_accuracy", "length_accuracy"}
    for split, rows in records.items():
        predictions = pd.read_csv(
            run / f"predictions_{split}.csv", dtype=str, keep_default_na=False
        )
        assert predictions.reference.tolist() == [row["label"] for row in rows]
        assert all(text.isdigit() or text == "" for text in predictions.prediction)
        assert required_metrics <= scores[split].keys()
