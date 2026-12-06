from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model

from data import EOS, PAD, SOS, decode_tokens, load_images, load_svhn

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "cnn_transformer"
SEED = 42
DATA_DIR = ROOT / "data/task3"
RUN_DIR = ROOT / "results/task3" / MODEL_NAME / f"seed{SEED}"
MODEL_PATH = RUN_DIR / "model.keras"
IMAGE_INDEX = 0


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


records, max_digits = load_svhn(DATA_DIR, split_seed=42)
test_records = records["test"]
record = test_records[IMAGE_INDEX]
image = load_images([record])
model = load_model(MODEL_PATH, compile=False)
model.jit_compile = False

tokens = predict_tokens(model, image, max_digits + 1)[0]
prediction = decode_tokens(tokens)
reference = record["label"]

if not prediction.isdigit():
    raise ValueError(f"Invalid digit prediction: {prediction!r}")

print("Model:", MODEL_PATH)
print("Input:", record["path"])
print("Prediction:", prediction)
print("Reference: ", reference)

plt.imshow(image[0])
plt.title(f"Prediction: {prediction} | Reference: {reference}")
plt.axis("off")
plt.show()

