"""Benchmark a compact image classifier on an official-training-only sample."""

import argparse
import csv
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import psutil
import tensorflow as tf
from PIL import Image

from .data import ARCHIVE, OUTPUT, letterbox, read_image, write_json

SEED = 20261214
BATCH = 16
COUNTS = {0: 256, 1: 64}


class EpochTimer(keras.callbacks.Callback):
    """Time complete epochs, including production of their batches."""

    def __init__(self):
        super().__init__()
        self.seconds = []

    def on_epoch_begin(self, epoch, logs=None):
        self.started = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(perf_counter() - self.started)


def peak_ram_mib():
    """Read the process resident-memory high-water mark."""
    if platform.system() == "Windows":
        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource

    divisor = 1024**2 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def sample_rows(manifest):
    """Select a stable stratified sample from the official training manifest."""
    with manifest.open(encoding="utf-8", newline="") as file:
        train = [row for row in csv.DictReader(file) if row["split"] == "train"]
    rng = np.random.default_rng(SEED)
    subset = []
    for label, count in COUNTS.items():
        candidates = sorted(row["image"] for row in train if int(row["label"]) == label)
        subset.extend((member, label) for member in rng.choice(candidates, count, replace=False))
    return [subset[i] for i in rng.permutation(len(subset))]


def main():
    """Run a single resolution/device configuration in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()
    width, height = args.size
    shape = (height, width, 3)
    reported_gpus = tf.config.list_physical_devices("GPU")
    if args.device == "GPU":
        if not reported_gpus:
            parser.error("TensorFlow did not detect a GPU")
        tf.config.set_visible_devices(reported_gpus[0], "GPU")
        tf.config.experimental.set_memory_growth(reported_gpus[0], True)
    else:
        tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(SEED)
    sample = sample_rows(args.output / "manifesto.csv")

    def load_images():
        with ZipFile(args.archive) as archive:
            for member, label in sample:
                image, _ = read_image(archive, member)
                resized = letterbox(image.convert("RGB"), args.size, Image.Resampling.BILINEAR)
                yield np.asarray(resized), np.array([label], dtype=np.float32)

    dataset = tf.data.Dataset.from_generator(
        load_images,
        output_signature=(tf.TensorSpec(shape, tf.uint8), tf.TensorSpec((1,), tf.float32)),
    )
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(sample)))
    dataset = dataset.batch(BATCH).prefetch(1)
    device = f"/{args.device}:0"
    with tf.device(device):
        model = keras.Sequential([
            keras.Input(shape, dtype="uint8"),
            keras.layers.Rescaling(1 / 255),
            keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.GlobalMaxPooling2D(),
            keras.layers.Dense(1),
        ])
        model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
        actual_device = model(tf.zeros((1, *shape), dtype=tf.uint8)).device
        timer = EpochTimer()
        history = model.fit(dataset, epochs=3, callbacks=[timer], shuffle=False, verbose=2)
    if not np.isfinite(history.history["loss"]).all():
        raise ValueError("Non-finite pilot loss")
    vram = None
    if args.device == "GPU":
        vram = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1024**2
    metrics = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__, "keras": keras.__version__,
        "backend": keras.backend.backend(), "device": actual_device,
        "tensorflow_gpus_before_configuration": [item.name for item in reported_gpus],
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "logical_cpu_cores": psutil.cpu_count(),
        "intra_op_threads": 6, "inter_op_threads": 2,
        "width": width, "height": height, "batch": BATCH,
        "seed": SEED, "class_counts": COUNTS,
        "sample": [str(member) for member, _ in sample],
        "parameters": model.count_params(),
        "epoch_seconds": timer.seconds,
        "median_post_warmup_seconds": statistics.median(timer.seconds[1:]),
        "process_peak_ram_mib": peak_ram_mib(),
        "tensorflow_peak_vram_mib": vram,
    }
    filename = f"piloto_{width}x{height}_{args.device.lower()}_{args.run}.json"
    write_json(args.output / filename, metrics)


if __name__ == "__main__":
    main()
