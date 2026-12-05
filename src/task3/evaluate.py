import json

import numpy as np
import pandas as pd

from src.common.metrics import sequence_metrics
from src.task3.data import EOS, PAD, SOS, decode_tokens, load_images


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


def evaluate_svhn(model, records, max_len, batch_size, output_dir):
    scores = {}
    for split, split_records in records.items():
        references = [record["label"] for record in split_records]
        predictions = []
        for start in range(0, len(split_records), batch_size):
            images = load_images(split_records[start:start + batch_size])
            tokens = predict_tokens(model, images, max_len)
            predictions.extend(decode_tokens(row) for row in tokens)
        scores[split] = sequence_metrics(references, predictions)
        pd.DataFrame({"reference": references, "prediction": predictions}).to_csv(
            output_dir / f"predictions_{split}.csv", index=False
        )

    (output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Test exact sequence accuracy: {scores['test']['exact_sequence_accuracy']:.4f}")
