"""CNN with an LSTM decoder and dot-product attention for SVHN digit recognition."""

import sys
from pathlib import Path
from tempfile import mkdtemp

import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.task3.data import VOCAB_SIZE, SVHNDataset, load_svhn
from src.task3.evaluate import evaluate_svhn


DATA_DIR = ROOT / "data/task3"
RESULTS_DIR = ROOT / "results/task3/cnn_lstm_attention"
SEED = 42
SPLIT_SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
GRADIENT_CLIP = 1.0
PATIENCE = 5
DEVICE = None
EMBEDDING_SIZE = 32


def build_model(max_len):
    image = layers.Input((64, 128, 3), name="image")
    decoder_input = layers.Input((max_len,), dtype="int32", name="decoder_input")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(image)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(HIDDEN_SIZE, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.AveragePooling2D(pool_size=(8, 1))(x)
    encoded = layers.Reshape((x.shape[2], HIDDEN_SIZE), name="horizontal_features")(x)

    summary = layers.GlobalAveragePooling1D()(encoded)
    state_h = layers.Dense(HIDDEN_SIZE, activation="tanh", name="state_h")(summary)
    state_c = layers.Dense(HIDDEN_SIZE, activation="tanh", name="state_c")(summary)
    embedded = layers.Embedding(VOCAB_SIZE, EMBEDDING_SIZE, name="token_embedding")(
        decoder_input
    )
    decoded = layers.LSTM(HIDDEN_SIZE, return_sequences=True, name="lstm_decoder")(
        embedded, initial_state=[state_h, state_c]
    )

    context = layers.Attention(name="attention")([decoded, encoded])
    decoded = layers.Concatenate(name="decoder_context")([decoded, context])

    logits = layers.Dense(VOCAB_SIZE, name="token_logits")(decoded)
    return Model([image, decoder_input], logits, name="cnn_lstm_attention")


def main():
    records, max_digits = load_svhn(DATA_DIR, split_seed=SPLIT_SEED)
    train = SVHNDataset(records["train"], max_digits, BATCH_SIZE, augment=True, seed=SEED)
    validation = SVHNDataset(records["validation"], max_digits, BATCH_SIZE)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = Path(mkdtemp(prefix=f"seed{SEED}_", dir=RESULTS_DIR))
    checkpoint = output_dir / "model.keras"

    tf.keras.utils.set_random_seed(SEED)
    with tf.device(DEVICE):
        model = build_model(max_digits + 1)
        model.summary()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=LEARNING_RATE, global_clipnorm=GRADIENT_CLIP
            ),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        model.fit(
            train,
            validation_data=validation,
            epochs=EPOCHS,
            callbacks=[
                ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
                EarlyStopping(monitor="val_loss", patience=PATIENCE),
                tf.keras.callbacks.TerminateOnNaN(),
            ],
            verbose=2,
        )
        model = tf.keras.models.load_model(checkpoint, compile=False)
        evaluate_svhn(model, records, max_digits + 1, BATCH_SIZE, output_dir)

    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
