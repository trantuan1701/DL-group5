import numpy as np
import pytest
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.models import load_model

from src.task2 import gru, lstm, lstm_attention
from src.task3 import cnn_bilstm, cnn_gru, cnn_lstm, cnn_lstm_attention, cnn_transformer
from src.task3.data import EOS, PAD, SOS, VOCAB_SIZE
from src.task3.evaluate import predict_tokens


@pytest.mark.parametrize(
    "script,parameter_count", [(gru, 41735), (lstm, 55105), (lstm_attention, 71815)]
)
def test_forecaster_builds_and_reloads(script, parameter_count, tmp_path):
    model = script.build_model(n_features=21, target_column=1)
    assert model.count_params() == parameter_count
    inputs = np.random.default_rng(42).normal(size=(2, script.INPUT_LENGTH, 21)).astype("float32")
    expected = model(inputs, training=False).numpy()
    assert expected.shape == (2, 5, 1)
    assert np.isfinite(expected).all()

    path = tmp_path / "model.keras"
    model.save(path)
    restored = load_model(path, compile=False)
    np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-6)


@pytest.mark.parametrize(
    "script", [cnn_lstm, cnn_gru, cnn_bilstm, cnn_lstm_attention, cnn_transformer]
)
def test_recognizer_trains_decodes_and_reloads(script, tmp_path):
    model = script.build_model(max_len=7)
    if script is cnn_transformer:
        assert model.count_params() == 180109
    model.compile(optimizer="adam", loss=SparseCategoricalCrossentropy(from_logits=True))
    images = np.random.default_rng(42).random((2, 64, 128, 3), dtype=np.float32)
    targets = np.array([[0, 1, EOS, PAD, PAD, PAD, PAD], [2, 4, 5, EOS, PAD, PAD, PAD]])
    decoder_input = np.column_stack((np.full(2, SOS), targets[:, :-1]))
    inputs = [images, decoder_input]
    weights = (targets != PAD).astype(np.float32)
    assert np.isfinite(model.train_on_batch(inputs, targets, sample_weight=weights)).all()
    expected = model(inputs, training=False).numpy()
    assert expected.shape == (2, 7, VOCAB_SIZE)

    path = tmp_path / "model.keras"
    model.save(path)
    restored = load_model(path, compile=False)
    np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-5)
    decoded = predict_tokens(restored, images, max_len=7)
    assert decoded.shape == (2, 7)
    assert not np.any(decoded == PAD)
    assert not np.any(decoded == SOS)
