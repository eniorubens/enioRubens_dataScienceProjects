"""Train and evaluate the compact whole-image CNN on the frozen development split."""

from __future__ import annotations

import argparse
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

from .data import ARCHIVE, letterbox, read_image, write_json
from .evaluation import evaluate_validation, save_threshold_rule, write_scores
from .splits import DEFAULT_SPLIT_DIR, SEED, load_split_manifests

BATCH = 16
DEFAULT_EXPERIMENTS_DIR = Path("outputs/experimentos")


def build_model(size: tuple[int, int]) -> keras.Model:
    """Build the pilot CNN; input is uint8 RGB and internally scaled to [0, 1]."""
    width, height = size
    shape = (height, width, 3)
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
    return model


def _images(archive_path: Path, rows: list[dict], size: tuple[int, int]):
    with ZipFile(archive_path) as archive:
        for row in rows:
            image, _ = read_image(archive, row["image"])
            yield np.asarray(letterbox(image.convert("RGB"), size, Image.Resampling.BILINEAR))


def _dataset(archive_path: Path, rows: list[dict], size: tuple[int, int], *, labels: bool):
    shape = (size[1], size[0], 3)
    def generator():
        for row, image in zip(rows, _images(archive_path, rows, size)):
            if labels:
                yield image, np.float32(row["label"])
            else:
                yield image
    signature = (tf.TensorSpec(shape, tf.uint8), tf.TensorSpec((), tf.float32)) if labels else tf.TensorSpec(shape, tf.uint8)
    ds = tf.data.Dataset.from_generator(generator, output_signature=signature)
    ds = ds.apply(tf.data.experimental.assert_cardinality(len(rows)))
    return ds.batch(BATCH).prefetch(1)


class ValidationCheckpoints(keras.callbacks.Callback):
    """Save independently evaluated snapshots at predeclared epochs."""

    def __init__(self, epochs, out, dataset, rows, split):
        super().__init__()
        self.epochs = set(epochs)
        self.out = out
        self.dataset = dataset
        self.rows = rows
        self.split = split

    def on_epoch_end(self, epoch, logs=None):
        number = epoch + 1
        if number not in self.epochs:
            return
        scores = self.model.predict(self.dataset, verbose=0).reshape(-1)
        rows = [
            {"image": row["image"], "score": float(score)}
            for row, score in zip(self.rows, scores, strict=True)
        ]
        result = evaluate_validation(rows, self.rows, self.split.area_terciles)
        result.update(
            epoch=number, split_sha256=self.split.split_sha256,
            run_id=self.out.name, fit_loss=float(logs["loss"]),
        )
        path = self.out / "checkpoints" / f"epoch_{number:03d}"
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / "modelo.keras")
        write_scores(path / "escores_validacao.csv", rows)
        save_threshold_rule(path / "limiar.json", result["threshold_rule"])
        write_json(path / "metricas.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--checkpoint-epochs", nargs="+", type=int, default=[])
    parser.add_argument("--smoke", action="store_true", help="Use small fit/validation subsets and one epoch")
    args = parser.parse_args()
    size = tuple(args.size)
    if min(size) <= 0 or args.epochs <= 0:
        parser.error("size and epochs must be positive")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(SEED)
    split, fit_rows, val_rows = load_split_manifests(args.split)
    if args.smoke:
        fit_rows = fit_rows[:40]
        val_rows = val_rows[:40]
        if {r["label"] for r in fit_rows} != {0, 1} or {r["label"] for r in val_rows} != {0, 1}:
            parser.error("smoke subsets must include both classes")
        epochs = 1
    else:
        epochs = args.epochs
    y = np.asarray([r["label"] for r in fit_rows], dtype=np.int32)
    n = len(y)
    class_weights = {c: n / (2 * int((y == c).sum())) for c in (0, 1)}
    weights = np.asarray([class_weights[int(label)] for label in y], dtype=np.float32)
    fit_ds = tf.data.Dataset.from_generator(
        lambda: ((x, np.float32(row["label"]), weights[i]) for i, (row, x) in enumerate(zip(fit_rows, _images(args.archive, fit_rows, size)))),
        output_signature=(tf.TensorSpec((size[1], size[0], 3), tf.uint8), tf.TensorSpec((), tf.float32), tf.TensorSpec((), tf.float32)),
    ).apply(tf.data.experimental.assert_cardinality(len(fit_rows))).batch(BATCH).prefetch(1)
    model = build_model(size)
    actual_device = model(tf.zeros((1, size[1], size[0], 3), dtype=tf.uint8)).device
    class Timer(keras.callbacks.Callback):
        def __init__(self): self.seconds = []
        def on_epoch_begin(self, epoch, logs=None): self.started = perf_counter()
        def on_epoch_end(self, epoch, logs=None): self.seconds.append(perf_counter() - self.started)
    timer = Timer()
    if any(epoch < 1 or epoch > epochs for epoch in args.checkpoint_epochs):
        parser.error("checkpoint epochs must be within the training run")
    out = args.output / args.run_id
    val_ds = _dataset(args.archive, val_rows, size, labels=False)
    checkpoints = ValidationCheckpoints(args.checkpoint_epochs, out, val_ds, val_rows, split)
    history = model.fit(fit_ds, epochs=epochs, shuffle=False, callbacks=[timer, checkpoints], verbose=2)
    fit_seconds = sum(timer.seconds)
    if not np.isfinite(history.history["loss"]).all():
        raise ValueError("Non-finite training loss")
    scores = model.predict(_dataset(args.archive, val_rows, size, labels=False), verbose=0).reshape(-1)
    score_rows = [{"image": row["image"], "score": float(score)} for row, score in zip(val_rows, scores)]
    result = evaluate_validation(score_rows, val_rows, split.area_terciles)
    result.update({"run_id": args.run_id, "split_sha256": split.split_sha256, "is_smoke": args.smoke})
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "modelo.keras")
    write_scores(out / "escores_validacao.csv", score_rows)
    save_threshold_rule(out / "limiar.json", result["threshold_rule"])
    write_json(out / "metricas.json", result)
    write_json(out / "parametros.json", {
        "run_id": args.run_id, "size_width_height": size, "batch": BATCH,
        "epochs": epochs, "checkpoint_epochs": args.checkpoint_epochs,
        "seed": SEED, "split_sha256": split.split_sha256,
        "fit_ids": [r["image"] for r in fit_rows], "validation_ids": [r["image"] for r in val_rows],
        "class_weights": class_weights, "normalization": "uint8 RGB / 255",
        "resize": "letterbox bilinear, centered zero padding", "shuffle": False,
        "optimizer": "Adam default", "loss": "binary cross-entropy from logits",
        "parameters": model.count_params(), "epoch_seconds": timer.seconds,
        "median_post_warmup_seconds": statistics.median(timer.seconds[1:]) if len(timer.seconds) > 1 else None,
        "device": actual_device,
        "fit_seconds": fit_seconds, "process_peak_ram_mib": psutil.Process().memory_info().peak_wset / 1024**2,
        "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
        "smoke": args.smoke,
    })
    restored = keras.models.load_model(out / "modelo.keras")
    again = restored.predict(_dataset(args.archive, val_rows, size, labels=False), verbose=0).reshape(-1)
    if not np.allclose(scores, again, rtol=1e-5, atol=1e-6):
        raise AssertionError("Reloaded model scores differ from stored scores")
    print(f"run={args.run_id} AP={result['average_precision']:.6f} reload_max_abs={np.max(np.abs(scores-again)):.3g}")


if __name__ == "__main__":
    main()
