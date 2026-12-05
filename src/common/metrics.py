import numpy as np


def regression_metrics(y_true, y_pred):
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape or len(true) == 0:
        raise ValueError("Metrics require equally sized, nonempty arrays")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics require finite values")
    error = pred - true
    sse = np.sum(error**2)
    variance = np.sum((true - true.mean()) ** 2)
    # R2 and NSE have the same formula for a single flattened target.
    score = float(1 - sse / variance) if variance > 0 else None
    return {
        "r2": score,
        "nse": score,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }


def forecast_metrics(actual, predicted):
    scores = {"overall": regression_metrics(actual, predicted)}
    for step in range(actual.shape[1]):
        scores[f"step_{step + 1}"] = regression_metrics(actual[:, step], predicted[:, step])
    return scores


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, char in enumerate(reference, start=1):
        current = [i]
        for j, other in enumerate(prediction, start=1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other))
            )
        previous = current
    return previous[-1]


def sequence_metrics(references, predictions):
    """Score SVHN digit strings. A prediction can be empty when decoding emits EOS first."""
    if not references or len(references) != len(predictions):
        raise ValueError("Metrics require equally sized, nonempty lists")
    pairs = list(zip(references, predictions))
    total_digits = sum(len(reference) for reference in references)
    exact = [reference == prediction for reference, prediction in pairs]
    position_hits = sum(
        position < len(prediction) and prediction[position] == reference[position]
        for reference, prediction in pairs
        for position in range(len(reference))
    )
    by_length = {}
    for length in sorted({len(reference) for reference in references}):
        selected = [
            reference == prediction
            for reference, prediction in pairs
            if len(reference) == length
        ]
        by_length[str(length)] = float(np.mean(selected))

    by_position = {}
    for position in range(max(map(len, references))):
        selected = [
            position < len(prediction) and prediction[position] == reference[position]
            for reference, prediction in pairs
            if position < len(reference)
        ]
        by_position[str(position + 1)] = float(np.mean(selected))

    confusion = np.zeros((10, 10), dtype=int)
    for reference, prediction in pairs:
        for true_digit, predicted_digit in zip(reference, prediction):
            confusion[int(true_digit), int(predicted_digit)] += 1

    numeric_pairs = [(int(reference), int(prediction)) for reference, prediction in pairs if prediction]
    numeric = None
    if numeric_pairs:
        actual, predicted = zip(*numeric_pairs)
        numeric = regression_metrics(actual, predicted)

    return {
        "exact_sequence_accuracy": float(np.mean(exact)),
        "cer": sum(edit_distance(reference, prediction) for reference, prediction in pairs) / total_digits,
        "digit_accuracy": position_hits / total_digits,
        "length_accuracy": float(
            np.mean([len(reference) == len(prediction) for reference, prediction in pairs])
        ),
        "accuracy_by_length": by_length,
        "accuracy_by_position": by_position,
        "confusion_matrix": confusion.tolist(),
        "numeric": numeric,
        "numeric_count": len(numeric_pairs),
        "invalid_predictions": len(pairs) - len(numeric_pairs),
    }
