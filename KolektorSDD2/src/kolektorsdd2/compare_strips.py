"""Compare validation metrics and single-image CPU latency on the frozen split."""

from __future__ import annotations

import argparse
import json
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from .cnn import DEFAULT_EXPERIMENTS_DIR, keras, tf
from .data import ARCHIVE, letterbox, read_image, write_json
from .evaluation import evaluate_validation, read_scores
from .splits import DEFAULT_SPLIT_DIR, load_split_manifests
from .texture import extract_descriptor_from_image


REFERENCES = (
    ("baseline_textura", "texture", None),
    ("cnn_100e_96x256", "whole_image", (96, 256)),
    ("cnn_100e_160x448", "whole_image", (160, 448)),
    ("mobilenet_100e_160x448", "whole_image", (160, 448)),
)
WARMUP_IMAGES = 20
INTRA_THREADS = 6
INTER_THREADS = 2


def resize_image(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(letterbox(image.convert("RGB"), size, Image.Resampling.BILINEAR))


def make_scorer(run, kind, size):
    if kind == "texture":
        estimator = joblib.load(run / "modelo.joblib")
        column = estimator.classes_.tolist().index(1)

        def score(image):
            features = extract_descriptor_from_image(image)
            return float(estimator.predict_proba(features[None, ...])[0, column])

        return score

    if kind == "strips":
        from .cnn_faixas import faixas_sobrepostas

        preprocess = faixas_sobrepostas
    else:
        preprocess = partial(resize_image, size=size)

    model = keras.models.load_model(run / "modelo.keras", compile=False)

    @tf.function
    def predict(inputs):
        return model(inputs, training=False)

    def score(image):
        prediction = predict(preprocess(image)[None, ...]).numpy()
        return float(prediction.item())

    return score


def measure(scorer, archive_path, rows):
    times = []
    scores = []
    with ZipFile(archive_path) as archive:
        for row in rows[:WARMUP_IMAGES]:
            image, _ = read_image(archive, row["image"])
            scorer(image)

        for row in rows:
            image, _ = read_image(archive, row["image"])
            start = perf_counter_ns()
            score = scorer(image)
            times.append((perf_counter_ns() - start) / 1_000_000)
            scores.append({"image": row["image"], "score": score})

    return scores, {
        "images": len(times),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def compare_run(run, kind, size, archive, split, rows):
    saved = json.loads((run / "metricas.json").read_text(encoding="utf-8"))
    if saved["split_sha256"] != split.split_sha256:
        raise ValueError(f"Split mismatch for {run}")

    stored_scores = read_scores(run / "escores_validacao.csv")
    metrics = evaluate_validation(stored_scores, rows, split.area_terciles)
    for key, value in metrics.items():
        if saved[key] != value:
            raise ValueError(f"Stored {key} does not match recomputation for {run}")

    scorer = make_scorer(run, kind, size)
    measured, latency = measure(scorer, archive, rows)
    recorded = {row["image"]: row["score"] for row in stored_scores}
    expected = np.array([recorded[row["image"]] for row in measured])
    actual = np.array([row["score"] for row in measured])
    # Batch-one inference can differ slightly from batched validation.
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    return {
        "run_id": run.name,
        "latency": latency,
        "batch_one_max_abs_score_delta": float(np.max(np.abs(actual - expected))),
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strips-run", required=True, help="Directory name of the completed strips run")
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_DIR)
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(INTRA_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(INTER_THREADS)
    split, _, val_rows = load_split_manifests(args.split)
    if any(not row["image"].startswith("train/") for row in val_rows):
        raise ValueError("The benchmark is restricted to the official training partition.")

    runs = (*REFERENCES, (args.strips_run, "strips", None))
    results = []
    with threadpool_limits(limits=INTRA_THREADS):
        for run_id, kind, size in runs:
            result = compare_run(args.experiments / run_id, kind, size, args.archive, split, val_rows)
            results.append(result)
            print(f"{run_id}  p50={result['latency']['median_ms']:.3f} ms")

    write_json(args.experiments / args.strips_run / "comparacao_validacao.json", {
        "split_sha256": split.split_sha256,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "warmup_images_per_model": WARMUP_IMAGES,
        "cpu_intra_op_threads": INTRA_THREADS,
        "cpu_inter_op_threads": INTER_THREADS,
        "batch_size": 1,
        "timed_scope": "decoded image to scalar score, including preprocessing",
        "models": results,
    })


if __name__ == "__main__":
    main()
