import json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model, layers

from data import EOS, PAD, SOS, VOCAB_SIZE, decode_tokens, load_images, load_svhn, make_targets

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/task3"
RESULTS_DIR = ROOT / "results/task3/cnn_transformer"
SEED = 42
SPLIT_SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
GRADIENT_CLIP = 1.0
EMBEDDING_SIZE = 32
ATTENTION_HEADS = 4
KEY_DIM = 16
FEED_FORWARD_SIZE = 128

def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, char in enumerate(reference, start=1):
        current = [i]
        for j, other in enumerate(prediction, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def predict_tokens(model, images, max_len):
    decoder_input = np.full((len(images), max_len), PAD, dtype=np.int32)
    decoder_input[:, 0] = SOS
    tokens = np.full_like(decoder_input, EOS)
    finished = np.zeros(len(images), dtype=bool)
    for step in range(max_len):
        logits = model([images, decoder_input], training=False).numpy()[:, step, :]
        logits[:, [PAD, SOS]] = -np.inf
        next_tokens = logits.argmax(axis=1)
        next_tokens[finished] = EOS
        tokens[:, step] = next_tokens
        finished |= next_tokens == EOS
        if finished.all():
            break
        if step + 1 < max_len:
            decoder_input[:, step + 1] = next_tokens
    return tokens


# load and prepare the dataset
records, max_digits = load_svhn(DATA_DIR, split_seed=SPLIT_SEED)
train_images = load_images(records["train"], np.random.default_rng(SEED))
validation_images = load_images(records["validation"])
test_images = load_images(records["test"])
train_decoder, train_targets, train_weights = make_targets(records["train"], max_digits)
validation_decoder, validation_targets, validation_weights = make_targets(records["validation"], max_digits)

# define the model
image = layers.Input((64, 128, 3), name="image")
decoder_input = layers.Input((max_digits + 1,), dtype="int32", name="decoder_input")

x = layers.Conv2D(32, 3, padding="same", activation="relu")(image)
x = layers.MaxPooling2D(2)(x)
x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = layers.MaxPooling2D(2)(x)
x = layers.Conv2D(HIDDEN_SIZE, 3, padding="same", activation="relu")(x)
x = layers.Conv2D(HIDDEN_SIZE, 3, padding="same", activation="relu")(x)
x = layers.MaxPooling2D(2)(x)
x = layers.AveragePooling2D(pool_size=(8, 1))(x)
encoded = layers.Reshape((x.shape[2], HIDDEN_SIZE), name="horizontal_features")(x)
positions = tf.keras.ops.cumsum(tf.keras.ops.ones_like(encoded[:, :, 0], dtype="int32"), axis=1) - 1
encoded = layers.Add()([encoded, layers.Embedding(int(encoded.shape[1]), HIDDEN_SIZE)(positions)])
attention = layers.MultiHeadAttention(num_heads=ATTENTION_HEADS, key_dim=KEY_DIM)(encoded, encoded)
encoded = layers.LayerNormalization()(layers.Add()([encoded, attention]))
projection = layers.Dense(FEED_FORWARD_SIZE, activation="relu")(encoded)
projection = layers.Dense(HIDDEN_SIZE)(projection)
encoded = layers.LayerNormalization()(layers.Add()([encoded, projection]))

embedded = layers.Embedding(VOCAB_SIZE, HIDDEN_SIZE, name="token_embedding")(decoder_input)
positions = tf.keras.ops.cumsum(tf.keras.ops.ones_like(embedded[:, :, 0], dtype="int32"), axis=1) - 1
decoded = layers.Add()([embedded, layers.Embedding(max_digits + 1, HIDDEN_SIZE)(positions)])
attention = layers.MultiHeadAttention(num_heads=ATTENTION_HEADS, key_dim=KEY_DIM)(decoded, decoded, use_causal_mask=True)
decoded = layers.LayerNormalization()(layers.Add()([decoded, attention]))
context = layers.MultiHeadAttention(num_heads=ATTENTION_HEADS, key_dim=KEY_DIM)(decoded, encoded)
decoded = layers.LayerNormalization()(layers.Add()([decoded, context]))
projection = layers.Dense(FEED_FORWARD_SIZE, activation="relu")(decoded)
projection = layers.Dense(HIDDEN_SIZE)(projection)
decoded = layers.LayerNormalization()(layers.Add()([decoded, projection]))
logits = layers.Dense(VOCAB_SIZE, name="token_logits")(decoded)
model = Model([image, decoder_input], logits, name="cnn_transformer")
model.summary()

# compile and fit the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, global_clipnorm=GRADIENT_CLIP),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)
model.fit(
    [train_images, train_decoder],
    train_targets,
    sample_weight=train_weights,
    validation_data=([validation_images, validation_decoder], validation_targets, validation_weights),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,
)

# save the model and evaluate every split
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
output_dir = RESULTS_DIR / f"seed{SEED}"
output_dir.mkdir(parents=True, exist_ok=True)
model.save(output_dir / "model.keras")

scores = {}
for split, split_records in records.items():
    references = [record["label"] for record in split_records]
    images = {"train": train_images, "validation": validation_images, "test": test_images}[split]
    predictions = []
    for start in range(0, len(images), BATCH_SIZE):
        tokens = predict_tokens(model, images[start:start + BATCH_SIZE], max_digits + 1)
        predictions.extend(decode_tokens(row) for row in tokens)
    pairs = list(zip(references, predictions))
    total_digits = sum(len(reference) for reference in references)
    exact = [reference == prediction for reference, prediction in pairs]
    hits = sum(
        position < len(prediction) and prediction[position] == reference[position]
        for reference, prediction in pairs
        for position in range(len(reference))
    )
    confusion = np.zeros((10, 10), dtype=int)
    for reference, prediction in pairs:
        for true_digit, predicted_digit in zip(reference, prediction):
            confusion[int(true_digit), int(predicted_digit)] += 1
    numeric_pairs = [(int(reference), int(prediction)) for reference, prediction in pairs if prediction]
    if numeric_pairs:
        numeric_true = np.asarray([pair[0] for pair in numeric_pairs], dtype="float64")
        numeric_pred = np.asarray([pair[1] for pair in numeric_pairs], dtype="float64")
        numeric_error = numeric_pred - numeric_true
        numeric_variance = np.sum((numeric_true - numeric_true.mean()) ** 2)
        numeric_score = float(1 - np.sum(numeric_error ** 2) / numeric_variance) if numeric_variance > 0 else None
        numeric = {
            "r2": numeric_score,
            "nse": numeric_score,
            "mae": float(np.mean(np.abs(numeric_error))),
            "rmse": float(np.sqrt(np.mean(numeric_error ** 2))),
        }
    else:
        numeric = None
    scores[split] = {
        "exact_sequence_accuracy": float(np.mean(exact)),
        "cer": sum(edit_distance(reference, prediction) for reference, prediction in pairs) / total_digits,
        "digit_accuracy": hits / total_digits,
        "length_accuracy": float(np.mean([len(reference) == len(prediction) for reference, prediction in pairs])),
        "confusion_matrix": confusion.tolist(),
        "numeric": numeric,
        "numeric_count": len(numeric_pairs),
        "invalid_predictions": len(pairs) - len(numeric_pairs),
    }
    pd.DataFrame({"reference": references, "prediction": predictions}).to_csv(
        output_dir / f"predictions_{split}.csv", index=False
    )

(output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
print(f"Test exact sequence accuracy: {scores['test']['exact_sequence_accuracy']:.4f}")
print(f"Results: {output_dir}")
