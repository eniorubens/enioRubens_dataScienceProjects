"""Train a compact multiple-instance CNN on three overlapping image strips."""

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

from .cnn import DEFAULT_EXPERIMENTS_DIR
from .data import ARCHIVE, letterbox, read_image, write_json
from .evaluation import evaluate_validation, save_threshold_rule, write_scores
from .splits import DEFAULT_SPLIT_DIR, SEED, load_split_manifests

STRIP_WIDTH = 224
STRIP_HEIGHT = 256
STRIP_STEP = 184
STRIP_TOPS = (0, 184, 368)
IMAGE_SIZE = (224, 624)
BATCH = 16


def faixas_sobrepostas(image: Image.Image) -> np.ndarray:
    """Letterbox RGB image to 224×624 and return three 224×256 strips.

    Strip tops are 0, 184, and 368 pixels, yielding 72 pixels of overlap
    between adjacent strips. Returned shape is (3, 256, 224, 3), uint8.
    """
    canvas = letterbox(image.convert("RGB"), IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(canvas, dtype=np.uint8)
    strips = np.stack([array[top : top + STRIP_HEIGHT] for top in STRIP_TOPS])
    if strips.shape != (3, STRIP_HEIGHT, STRIP_WIDTH, 3):
        raise ValueError(f"Unexpected strip tensor shape: {strips.shape}")
    return strips


def build_model() -> keras.Model:
    """Build shared compact CNN, returning the maximum of three strip logits."""
    strip_model = keras.Sequential([
        keras.Input((STRIP_HEIGHT, STRIP_WIDTH, 3), dtype="uint8"),
        keras.layers.Rescaling(1 / 255),
        keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.GlobalMaxPooling2D(),
        keras.layers.Dense(1),
    ], name="cnn_faixa_compartilhada")
    inputs = keras.Input((3, STRIP_HEIGHT, STRIP_WIDTH, 3), dtype="uint8")
    strip_logits = keras.layers.TimeDistributed(strip_model)(inputs)
    logits = keras.layers.GlobalMaxPooling1D(name="max_faixas")(strip_logits)
    model = keras.Model(inputs, logits, name="cnn_compacta_tres_faixas")
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def _images(archive_path: Path, rows: list[dict]):
    with ZipFile(archive_path) as archive:
        for row in rows:
            image, _ = read_image(archive, row["image"])
            yield faixas_sobrepostas(image)


def _dataset(archive_path: Path, rows: list[dict], *, labels: bool):
    shape = (3, STRIP_HEIGHT, STRIP_WIDTH, 3)

    def generator():
        for row, image in zip(rows, _images(archive_path, rows), strict=True):
            if labels:
                yield image, np.float32(row["label"])
            else:
                yield image

    signature = (tf.TensorSpec(shape, tf.uint8), tf.TensorSpec((), tf.float32)) if labels else tf.TensorSpec(shape, tf.uint8)
    return tf.data.Dataset.from_generator(generator, output_signature=signature).apply(
        tf.data.experimental.assert_cardinality(len(rows))
    ).batch(BATCH).prefetch(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--run-id", default="cnn_faixas_100e_224x624_h256_o72")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(SEED)
    split, fit_rows, val_rows = load_split_manifests(args.split)
    fit_ids = [r["image"] for r in fit_rows]
    val_ids = [r["image"] for r in val_rows]
    if any(not image_id.startswith("train/") for image_id in fit_ids + val_ids):
        parser.error("fit and validation IDs must refer only to train/ archive members")
    epochs = 1 if args.smoke else args.epochs
    if args.smoke:
        fit_rows, val_rows = fit_rows[:40], val_rows[:40]
        if {r["label"] for r in fit_rows} != {0, 1} or {r["label"] for r in val_rows} != {0, 1}:
            parser.error("smoke subsets must include both classes")
    y = np.asarray([r["label"] for r in fit_rows], dtype=np.int32)
    class_weights = {c: len(y) / (2 * int((y == c).sum())) for c in (0, 1)}
    sample_weights = np.asarray([class_weights[int(label)] for label in y], dtype=np.float32)
    out = args.output / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    fit_ds = tf.data.Dataset.from_generator(
        lambda: ((x, np.float32(row["label"]), sample_weights[i]) for i, (row, x) in enumerate(zip(fit_rows, _images(args.archive, fit_rows), strict=True))),
        output_signature=(tf.TensorSpec((3, STRIP_HEIGHT, STRIP_WIDTH, 3), tf.uint8), tf.TensorSpec((), tf.float32), tf.TensorSpec((), tf.float32)),
    ).apply(tf.data.experimental.assert_cardinality(len(fit_rows))).batch(BATCH).prefetch(1)
    model = build_model()
    timer = []

    class Timer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None): self.started = perf_counter()
        def on_epoch_end(self, epoch, logs=None): timer.append(perf_counter() - self.started)

    started = perf_counter()
    history = model.fit(fit_ds, epochs=epochs, shuffle=False, callbacks=[Timer()], verbose=2)
    if not np.isfinite(history.history["loss"]).all():
        raise ValueError("Non-finite training loss")
    scores = model.predict(_dataset(args.archive, val_rows, labels=False), verbose=0).reshape(-1)
    score_rows = [{"image": row["image"], "score": float(score)} for row, score in zip(val_rows, scores, strict=True)]
    result = evaluate_validation(score_rows, val_rows, split.area_terciles)
    result.update(run_id=args.run_id, split_sha256=split.split_sha256, is_smoke=args.smoke)
    model.save(out / "modelo.keras")
    write_scores(out / "escores_validacao.csv", score_rows)
    save_threshold_rule(out / "limiar.json", result["threshold_rule"])
    write_json(out / "metricas.json", result)
    write_json(out / "parametros.json", {
        "run_id": args.run_id, "image_size_width_height": IMAGE_SIZE,
        "strip_width_height": [STRIP_WIDTH, STRIP_HEIGHT], "strip_tops": STRIP_TOPS,
        "overlap_pixels": STRIP_HEIGHT - STRIP_STEP, "batch_images": BATCH,
        "epochs": epochs, "seed": SEED, "split_sha256": split.split_sha256,
        "fit_ids": fit_ids, "validation_ids": val_ids,
        "class_weights": class_weights, "aggregation": "maximum of shared strip logits",
        "resize": "letterbox bilinear, centered zero padding", "shuffle": False,
        "optimizer": "Adam default", "loss": "binary cross-entropy from logits",
        "parameters": model.count_params(), "epoch_seconds": timer,
        "median_post_warmup_seconds": statistics.median(timer[1:]) if len(timer) > 1 else None,
        "fit_seconds": sum(timer), "wall_seconds": perf_counter() - started,
        "process_peak_ram_mib": psutil.Process().memory_info().peak_wset / 1024**2,
        "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
        "smoke": args.smoke,
    })
    restored = keras.models.load_model(out / "modelo.keras")
    again = restored.predict(_dataset(args.archive, val_rows, labels=False), verbose=0).reshape(-1)
    if not np.allclose(scores, again, rtol=1e-5, atol=1e-6):
        raise AssertionError("Reloaded model scores differ from stored scores")
    print(f"run={args.run_id} AP={result['average_precision']:.6f} reload_max_abs={np.max(np.abs(scores-again)):.3g}")


if __name__ == "__main__":
    main()
