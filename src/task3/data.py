import math
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageEnhance
from tensorflow.keras.utils import PyDataset


PAD = 10
EOS = 11
SOS = 12
VOCAB_SIZE = 13


def encode_label(label):
    """Convert a digit string to token IDs, including EOS."""
    return [int(digit) for digit in label] + [EOS]


def decode_tokens(tokens):
    """Convert token IDs back to a digit string, stopping at EOS."""
    text = ""
    for token in tokens:
        if token == EOS:
            break
        if token < PAD:
            text += str(token)
    return text


def read_box_field(file, field):
    values = field[()].ravel()
    if h5py.check_dtype(ref=field.dtype) is not None:
        return [file[ref][0, 0] for ref in values]
    return values.tolist()


def read_annotations(folder):
    """Read SVHN labels and bounding boxes from one train/test folder."""
    records = []
    with h5py.File(folder / "digitStruct.mat", "r") as file:
        names = file["digitStruct/name"]
        boxes = file["digitStruct/bbox"]
        for index in range(len(names)):
            name = "".join(chr(int(char)) for char in file[names[index, 0]][()].ravel())
            box = file[boxes[index, 0]]
            fields = {
                key: read_box_field(file, box[key])
                for key in ("label", "left", "top", "width", "height")
            }

            order = np.argsort(fields["left"], kind="stable")
            label = "".join(str(int(fields["label"][i]) % 10) for i in order)
            left = min(fields["left"])
            top = min(fields["top"])
            right = max(x + width for x, width in zip(fields["left"], fields["width"]))
            bottom = max(y + height for y, height in zip(fields["top"], fields["height"]))
            records.append(
                {"path": folder / name, "label": label, "bbox": (left, top, right, bottom)}
            )
    return records


def prepare_image(image, bbox, rng=None):
    """Crop one house number, resize it, and pad it to RGB 64x128."""
    left, top, right, bottom = bbox
    margin_x = (right - left) * 0.05
    margin_y = (bottom - top) * 0.05
    image = image.crop((
        max(0, math.floor(left - margin_x)),
        max(0, math.floor(top - margin_y)),
        min(image.width, math.ceil(right + margin_x)),
        min(image.height, math.ceil(bottom + margin_y)),
    ))
    scale = min(128 / image.width, 64 / image.height)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.BILINEAR,
    )
    if rng is not None:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.1))

    canvas = Image.new("RGB", (128, 64))
    canvas.paste(image, ((128 - image.width) // 2, (64 - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def load_images(records, rng=None):
    images = []
    for record in records:
        with Image.open(record["path"]) as image:
            images.append(prepare_image(image, record["bbox"], rng))
    return np.stack(images)


def make_targets(records, max_digits):
    """Make target tokens and teacher-forcing inputs for one batch."""
    targets = np.full((len(records), max_digits + 1), PAD, dtype=np.int32)
    for index, record in enumerate(records):
        tokens = encode_label(record["label"])
        targets[index, :len(tokens)] = tokens
    decoder_input = np.empty_like(targets)
    decoder_input[:, 0] = SOS
    decoder_input[:, 1:] = targets[:, :-1]
    weights = (targets != PAD).astype(np.float32)
    return decoder_input, targets, weights


class SVHNDataset(PyDataset):
    """Small Keras dataset that reads one batch of SVHN images at a time."""

    def __init__(self, records, max_digits, batch_size=64, augment=False, seed=42):
        super().__init__()
        self.records = records
        self.max_digits = max_digits
        self.batch_size = batch_size
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return math.ceil(len(self.records) / self.batch_size)

    def __getitem__(self, index):
        start = index * self.batch_size
        batch_records = self.records[start : start + self.batch_size]
        rng = np.random.default_rng(self.seed + index) if self.augment else None
        images = load_images(batch_records, rng)
        decoder_input, targets, weights = make_targets(batch_records, self.max_digits)
        return (images, decoder_input), targets, weights


def load_svhn(data_dir, split_seed=42):
    """Read annotations and split SVHN train data into train and validation."""
    data_dir = Path(data_dir)
    all_train = read_annotations(data_dir / "train")
    test = read_annotations(data_dir / "test")
    indices = np.random.default_rng(split_seed).permutation(len(all_train))
    train_count = int(0.9 * len(indices))
    records = {
        "train": [all_train[i] for i in indices[:train_count]],
        "validation": [all_train[i] for i in indices[train_count:]],
        "test": test,
    }
    max_digits = max(len(record["label"]) for record in all_train)
    return records, max_digits
