import json

import numpy as np
import pandas as pd
from PIL import Image

from src.task2.data import load_aligned_weather
from src.task3.data import (
    EOS,
    PAD,
    SOS,
    SVHNDataset,
    VOCAB_SIZE,
    decode_tokens,
    encode_label,
    prepare_image,
)


def test_weather_loads_selected_split_with_common_target_times(tmp_path):
    (tmp_path / "scaler_params.json").write_text(json.dumps({
        "feature_names": ["T (degC)"],
        "mean": [0],
        "std": [1],
    }))
    rows = np.arange(160, dtype=np.float32)
    pd.DataFrame({"T (degC)": rows}).to_parquet(tmp_path / "test.parquet")

    expected_targets = np.array([rows[start:start + 5] for start in range(144, 156)])
    for length in (1, 72, 144):
        datasets, _ = load_aligned_weather(tmp_path, length, 5, splits=("test",))
        assert set(datasets) == {"test"}
        inputs, targets = datasets["test"]
        assert inputs.shape == (12, length, 1)
        np.testing.assert_array_equal(inputs[:, -1, 0], rows[143:155])
        np.testing.assert_array_equal(targets[:, :, 0], expected_targets)


def test_label_encoding_round_trip():
    encoded = encode_label("01")
    assert encoded == [0, 1, EOS]
    assert decode_tokens(encoded + [PAD]) == "01"
    assert VOCAB_SIZE == 13


def test_image_preserves_aspect_ratio_and_pads():
    image = Image.new("RGB", (20, 40), color="white")
    x = prepare_image(image, (0, 0, 20, 40))
    assert x.shape == (64, 128, 3)
    assert x[:, 0, :].sum() == 0
    assert x[:, 64, :].min() == 1


def test_augmentation_is_repeatable_for_the_same_seed():
    image = Image.new("RGB", (20, 40), color=(100, 100, 100))
    first = prepare_image(image, (0, 0, 20, 40), rng=np.random.default_rng(42))
    second = prepare_image(image, (0, 0, 20, 40), rng=np.random.default_rng(42))
    np.testing.assert_equal(first, second)


def test_dataset_makes_autoregressive_tokens(tmp_path):
    path = tmp_path / "1.png"
    Image.new("RGB", (20, 40)).save(path)
    records = [{"path": path, "bbox": (0, 0, 20, 40), "label": "01"}]
    dataset = SVHNDataset(records, max_digits=3, batch_size=1)
    (x, decoder_input), targets, weights = dataset[0]
    assert x.shape == (1, 64, 128, 3)
    assert decoder_input.tolist() == [[SOS, 0, 1, EOS]]
    assert targets.tolist() == [[0, 1, EOS, PAD]]
    assert weights.tolist() == [[1, 1, 1, 0]]
    assert decode_tokens(targets[0]) == "01"
