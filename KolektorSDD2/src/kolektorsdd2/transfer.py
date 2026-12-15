"""Train a frozen ImageNet MobileNetV3Small on the frozen development split."""

from __future__ import annotations

import argparse
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter

os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import psutil
import tensorflow as tf

from .cnn import BATCH, DEFAULT_EXPERIMENTS_DIR, ValidationCheckpoints, _dataset, _images
from .data import ARCHIVE, write_json
from .evaluation import evaluate_validation, save_threshold_rule, write_scores
from .splits import DEFAULT_SPLIT_DIR, SEED, load_split_manifests

SIZE = (160, 448)
WEIGHTS_URL = (
    "https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v3/"
    "weights_mobilenet_v3_small_224_1.0_float_no_top_v2.h5"
)
WEIGHTS_MD5 = "d3e8ec802a04aa4fc771ee12a9a9b836"


class EpochTimer(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.seconds = []

    def on_epoch_begin(self, epoch, logs=None):
        self.started = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(perf_counter() - self.started)


def build_model(size: tuple[int, int] = SIZE, *, weights: str | None = "imagenet") -> keras.Model:
    """Accept uint8 RGB; MobileNet's built-in preprocessing scales [0, 255] to [-1, 1]."""
    width, height = size
    inputs = keras.Input((height, width, 3), dtype="uint8")
    base = keras.applications.MobileNetV3Small(
        input_shape=(height, width, 3), include_top=False, weights=weights,
        pooling="avg", include_preprocessing=True,
    )
    base.trainable = False
    x = base(inputs, training=False)
    outputs = keras.layers.Dense(1, name="defect_logit")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--run-id", default="mobilenetv3small_frozen_160x448")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--checkpoint-epochs", nargs="+", type=int, default=[])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    epochs = 1 if args.smoke else args.epochs
    if epochs < 1 or any(epoch < 1 or epoch > epochs for epoch in args.checkpoint_epochs):
        parser.error("epochs must be positive and checkpoint epochs must be within the run")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(6)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(SEED)
    split, fit_rows, val_rows = load_split_manifests(args.split)
    if args.smoke:
        fit_rows, val_rows = fit_rows[:40], val_rows[:40]
        if any({r["label"] for r in part} != {0, 1} for part in (fit_rows, val_rows)):
            parser.error("smoke subsets must include both classes")
    y = np.asarray([r["label"] for r in fit_rows], dtype=np.int32)
    n = len(y)
    class_weights = {c: n / (2 * int((y == c).sum())) for c in (0, 1)}
    sample_weights = np.asarray([class_weights[int(v)] for v in y], np.float32)

    def training_rows():
        for row, image, weight in zip(fit_rows, _images(args.archive, fit_rows, SIZE), sample_weights):
            yield image, np.float32(row["label"]), weight
    ds = tf.data.Dataset.from_generator(training_rows, output_signature=(
        tf.TensorSpec((SIZE[1], SIZE[0], 3), tf.uint8), tf.TensorSpec((), tf.float32), tf.TensorSpec((), tf.float32)
    )).apply(tf.data.experimental.assert_cardinality(len(fit_rows))).batch(BATCH).prefetch(1)
    model = build_model()
    timer = EpochTimer()
    out = args.output / args.run_id
    val_ds = _dataset(args.archive, val_rows, SIZE, labels=False)
    checkpoints = ValidationCheckpoints(args.checkpoint_epochs, out, val_ds, val_rows, split)
    history = model.fit(ds, epochs=epochs, shuffle=False, callbacks=[timer, checkpoints], verbose=2)
    fit_seconds = sum(timer.seconds)
    if not np.isfinite(history.history["loss"]).all():
        raise ValueError("Non-finite training loss")
    scores = model.predict(_dataset(args.archive, val_rows, SIZE, labels=False), verbose=0).reshape(-1)
    score_rows = [{"image": row["image"], "score": float(score)} for row, score in zip(val_rows, scores)]
    result = evaluate_validation(score_rows, val_rows, split.area_terciles)
    result.update({"run_id": args.run_id, "split_sha256": split.split_sha256, "is_smoke": args.smoke})
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "modelo.keras")
    write_scores(out / "escores_validacao.csv", score_rows)
    save_threshold_rule(out / "limiar.json", result["threshold_rule"])
    write_json(out / "metricas.json", result)
    write_json(out / "parametros.json", {
        "run_id": args.run_id, "size_width_height": SIZE, "batch": BATCH,
        "epochs": epochs, "checkpoint_epochs": args.checkpoint_epochs,
        "seed": SEED, "split_sha256": split.split_sha256,
        "fit_ids": [r["image"] for r in fit_rows], "validation_ids": [r["image"] for r in val_rows],
        "class_weights": class_weights, "normalization": "uint8 RGB [0,255]; MobileNetV3 built-in rescaling [0,255] to [-1,1]",
        "base": "keras.applications.MobileNetV3Small",
        "weights": f"ImageNet official Keras weights, alpha=1.0, no_top v2; {WEIGHTS_URL}; MD5 {WEIGHTS_MD5}",
        "base_frozen": True, "parameters": model.count_params(), "trainable_parameters": sum(int(np.prod(v.shape)) for v in model.trainable_weights),
        "epoch_seconds": timer.seconds, "median_post_warmup_seconds": statistics.median(timer.seconds[1:]) if len(timer.seconds) > 1 else None,
        "device": "CPU", "fit_seconds": fit_seconds, "process_peak_ram_mib": psutil.Process().memory_info().peak_wset / 1024**2,
        "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__, "smoke": args.smoke,
    })
    restored = keras.models.load_model(out / "modelo.keras")
    again = restored.predict(_dataset(args.archive, val_rows, SIZE, labels=False), verbose=0).reshape(-1)
    if not np.allclose(scores, again, rtol=1e-5, atol=1e-6):
        raise AssertionError("Reloaded model scores differ from stored scores")
    print(f"run={args.run_id} AP={result['average_precision']:.6f} reload_max_abs={np.max(np.abs(scores-again)):.3g}")


if __name__ == "__main__":
    main()
