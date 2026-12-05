"""LSTM encoder-decoder with cross-attention for five-step temperature forecasting."""

import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.task2.data import load_aligned_weather
from src.task2.evaluate import save_forecast


DATA_DIR = ROOT / "data/task2"
RESULTS_DIR = ROOT / "results/task2/lstm_attention"
INPUT_LENGTH = 144
HORIZON = 5
HIDDEN_SIZE = 64
SEED = 42
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MIN_LEARNING_RATE = 0.00001
GRADIENT_CLIP = 1.0
PATIENCE = 14
LR_PATIENCE = 3
DEVICE = None
ATTENTION_HEADS = 4
KEY_DIM = 16


def build_model(n_features, target_column):
    inputs = layers.Input((INPUT_LENGTH, n_features))
    encoded, hidden, _ = layers.LSTM(
        HIDDEN_SIZE, return_sequences=True, return_state=True
    )(inputs)
    decoder_input = layers.RepeatVector(HORIZON)(hidden)
    decoded = layers.LSTM(HIDDEN_SIZE, return_sequences=True)(decoder_input)
    attended = layers.MultiHeadAttention(num_heads=ATTENTION_HEADS, key_dim=KEY_DIM)(
        decoded, encoded
    )

    latest = inputs[:, -1:, target_column:target_column + 1]
    recent = inputs[:, -7:-1, target_column:target_column + 1]
    offsets = layers.Flatten()(recent - latest)
    context = layers.RepeatVector(HORIZON)(offsets)
    decoded = layers.Concatenate()([decoded, attended, context])
    change = layers.TimeDistributed(layers.Dense(1))(decoded)
    outputs = layers.Add()([latest, change])
    return Model(inputs, outputs, name="lstm_attention")


def calibrate_model(model, x_val, y_val):
    predictions = model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
    bias = (predictions - y_val).mean(axis=0)
    outputs = layers.Rescaling(1.0, offset=(-bias).tolist(), name="validation_bias")(
        model.output
    )
    return Model(model.input, outputs, name="lstm_attention_calibrated"), bias


def main():
    datasets, stats = load_aligned_weather(DATA_DIR, INPUT_LENGTH, HORIZON)
    x_train, y_train = datasets["train"]
    x_val, y_val = datasets["validation"]
    x_test, y_test = datasets["test"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix=f"seed{SEED}_", dir=RESULTS_DIR))
    checkpoint = output_dir / "model.keras"

    tf.keras.utils.set_random_seed(SEED)
    with tf.device(DEVICE):
        model = build_model(x_train.shape[-1], stats["target_column"])
        model.summary()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=LEARNING_RATE, global_clipnorm=GRADIENT_CLIP
            ),
            loss="mse",
        )
        model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS,
            shuffle=False,
            callbacks=[
                ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
                EarlyStopping(monitor="val_loss", patience=PATIENCE),
                ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=LR_PATIENCE,
                    min_lr=MIN_LEARNING_RATE,
                ),
                tf.keras.callbacks.TerminateOnNaN(),
            ],
            verbose=2,
        )
        model = tf.keras.models.load_model(checkpoint, compile=False)
        model, bias = calibrate_model(model, x_val, y_val)
        model.save(output_dir / "calibrated.keras")
        (output_dir / "bias_celsius.json").write_text(
            json.dumps((bias.ravel() * stats["std"]).tolist(), indent=2) + "\n"
        )
        predicted = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)

    save_forecast(output_dir, y_test, predicted, stats)
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
