"""Rehearse or run the frozen KolektorSDD2 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import cnn, cnn_faixas, texture
from .compare_strips import (
    INTER_THREADS,
    INTRA_THREADS,
    WARMUP_IMAGES,
    make_scorer,
    measure,
)
from .data import ARCHIVE, read_image, write_csv, write_json
from .evaluation import apply_threshold, evaluate_with_threshold, load_threshold_rule, read_scores
from .splits import DEFAULT_SPLIT_DIR, load_split_manifests

MANIFEST = Path("outputs/congelamento/manifesto_teste_oficial_v1.json")
MANIFEST_SHA256 = "b4c45282ca4ab05f1f0fdd9fa7f083b0aefdf829193e003459988ef6ad0885ce"
ARCHIVE_SHA256 = "edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8"
OFFICIAL_OUTPUT = Path("outputs/teste_oficial")


def check_hash(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def load_freeze():
    check_hash(MANIFEST, MANIFEST_SHA256)
    frozen = json.loads(MANIFEST.read_bytes())
    files = frozen["development_split_files"]
    for model in frozen["models"]:
        files = [*files, *model["files"]]
    for file in files:
        check_hash(Path(file["path"]), file["sha256"])

    split, fit, validation = load_split_manifests(DEFAULT_SPLIT_DIR)
    if (split.split_sha256 != frozen["development_split_sha256"]
            or split.area_terciles != frozen["area_terciles_from_fit"]):
        raise ValueError("Development split or area cuts differ from the freeze")
    if any(not row["image"].startswith("train/") for row in [*fit, *validation]):
        raise ValueError("Development rows must belong to the official training partition")
    return frozen, fit, validation


def official_rows(archive_path, development):
    """Read and validate the official image-mask pairs after the development rehearsal."""
    check_hash(archive_path, ARCHIVE_SHA256)
    development_ids = {PurePosixPath(row["image"]).stem for row in development}
    with ZipFile(archive_path) as archive:
        entries = [
            name for name in archive.namelist()
            if PurePosixPath(name).parent == PurePosixPath("test") and name.endswith(".png")
        ]
        images = {name for name in entries if not name.endswith("_GT.png")}
        masks = {name.removesuffix("_GT.png") + ".png" for name in entries if name.endswith("_GT.png")}
        if len(entries) != 2 * len(images) or images != masks or len(images) != 1004:
            raise ValueError("Unexpected inventory of official image-mask pairs")
        if development_ids & {PurePosixPath(name).stem for name in images}:
            raise ValueError("Official test and development share image IDs")

        rows = []
        for name in sorted(images):
            image, _ = read_image(archive, name)
            mask, _ = read_image(archive, name.removesuffix(".png") + "_GT.png")
            pixels = np.asarray(mask)
            if (image.mode != "RGB" or image.size != mask.size or pixels.ndim != 2
                    or not np.isin(pixels, (0, 255)).all()):
                raise ValueError(f"Invalid official image-mask pair for {name}")
            area = int(np.count_nonzero(pixels))
            rows.append({"image": name, "label": int(area > 0), "mask_pixels": area})
    if sum(row["label"] for row in rows) != 110:
        raise ValueError("Unexpected official positive count")
    return rows


def score_rows(model, archive_path, rows):
    run = Path("outputs/experimentos") / model["run_id"]
    size = tuple(model["image_width_height"])
    kind = model["kind"]
    ids = [row["image"] for row in rows]
    if kind == "texture":
        if size != texture.IMAGE_SIZE:
            raise ValueError("Texture resolution differs from the freeze")
        features, _, ids, _ = texture.extract_features_from_archive(archive_path, rows, size=size)
        estimator = joblib.load(run / "modelo.joblib")
        scores = estimator.predict_proba(features)[:, estimator.classes_.tolist().index(1)]
    else:
        if kind == "strips":
            geometry = {
                "strip_width_height": [cnn_faixas.STRIP_WIDTH, cnn_faixas.STRIP_HEIGHT],
                "strip_tops": list(cnn_faixas.STRIP_TOPS),
                "overlap_pixels": cnn_faixas.STRIP_HEIGHT - cnn_faixas.STRIP_STEP,
                "aggregation": "maximum of shared strip logits",
            }
            if size != cnn_faixas.IMAGE_SIZE or geometry != model["strip_geometry"]:
                raise ValueError("Strip geometry differs from the freeze")
            dataset = cnn_faixas._dataset(archive_path, rows, labels=False)
        elif kind == "whole_image":
            dataset = cnn._dataset(archive_path, rows, size, labels=False)
        else:
            raise ValueError(f"Unknown frozen model kind: {kind}")
        network = cnn.keras.models.load_model(run / "modelo.keras", compile=False)
        scores = network.predict(dataset, verbose=0).reshape(-1)
    return [{"image": image_id, "score": float(score)} for image_id, score in zip(ids, scores, strict=True)]


def verify_validation(model, scores, metrics):
    run = Path("outputs/experimentos") / model["run_id"]
    rule = model["threshold_rule"]
    if load_threshold_rule(run / "limiar.json") != rule:
        raise ValueError(f"Threshold mismatch for {run.name}")
    previous = {
        row["image"]: row for row in apply_threshold(read_scores(run / "escores_validacao.csv"), rule)
    }
    current = {row["image"]: row for row in apply_threshold(scores, rule)}
    if previous.keys() != current.keys():
        raise ValueError(f"Validation IDs differ for {run.name}")
    different = [key for key in previous if previous[key]["alert"] != current[key]["alert"]]
    if different:
        raise ValueError(f"Validation alerts differ for {run.name}: {different}")
    expected = np.array([previous[key]["score"] for key in previous])
    actual = np.array([current[key]["score"] for key in previous])
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, err_msg=run.name)
    saved = json.loads((run / "metricas.json").read_bytes())
    if any(saved[key] != value for key, value in metrics.items()):
        raise ValueError(f"Validation metrics differ for {run.name}")
    return {"ids_checked": len(current), "alert_mismatches": 0,
            "max_abs_score_delta": float(np.max(np.abs(actual - expected)))}


def evaluate_models(frozen, archive_path, rows, *, verify):
    results = []
    for model in frozen["models"]:
        scores = score_rows(model, archive_path, rows)
        rule = model["threshold_rule"]
        metrics = evaluate_with_threshold(scores, rows, rule, frozen["area_terciles_from_fit"])
        result = {"run_id": model["run_id"], **metrics}
        if verify:
            result["validation_verification"] = verify_validation(model, scores, metrics)
            print(f'{model["run_id"]}: {len(scores)} IDs, 0 alert mismatches', flush=True)
        predictions = apply_threshold(scores, rule)
        results.append((model, result, predictions))
    return results


def save_evaluation(output, results, rows, archive_path, *, official):
    output.parent.mkdir(parents=True, exist_ok=True)
    by_id = {row["image"]: row for row in rows}
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "evaluation"
        staging.mkdir()
        for model, result, predictions in results:
            run_id = model["run_id"]
            directory = staging / run_id
            directory.mkdir()
            with threadpool_limits(limits=INTRA_THREADS):
                scorer = make_scorer(
                    Path("outputs/experimentos") / run_id,
                    model["kind"], tuple(model["image_width_height"]),
                )
                _, result["latency"] = measure(scorer, archive_path, rows)
            for prediction in predictions:
                row = by_id[prediction["image"]]
                prediction.update(label=row["label"], mask_pixels=row["mask_pixels"])
                prediction["error"] = (
                    "false_positive" if prediction["alert"] and not row["label"]
                    else "false_negative" if row["label"] and not prediction["alert"]
                    else ""
                )
            write_csv(directory / "predicoes.csv", predictions)
        write_json(staging / "avaliacao.json", {
            "partition": "official_test" if official else "development_validation",
            "freeze_manifest": MANIFEST.as_posix(),
            "freeze_manifest_sha256": MANIFEST_SHA256,
            "neural_scoring_batch_size": cnn.BATCH,
            "latency": {
                "device": "CPU", "batch_size": 1, "warmup_images": WARMUP_IMAGES,
                "scope": "decoded image to scalar score, including preprocessing",
                "tensorflow_intra_op_threads": INTRA_THREADS,
                "tensorflow_inter_op_threads": INTER_THREADS,
                "native_threadpool_limit": INTRA_THREADS,
                "platform": platform.platform(), "processor": platform.processor(),
                "tensorflow": cnn.tf.__version__, "keras": cnn.keras.__version__,
            },
            "models": [result for _, result, _ in results],
        })
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-test", action="store_true", help="Open and score the official partition")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, help="New directory for a validation rehearsal")
    args = parser.parse_args()
    if args.official_test and args.output is not None:
        parser.error("The official evaluation uses its fixed output directory")
    output = OFFICIAL_OUTPUT if args.official_test else args.output or Path("outputs/ensaio_validacao_v1")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if not args.official_test and output.resolve() == OFFICIAL_OUTPUT.resolve():
        parser.error("The official output directory is reserved")

    cnn.tf.config.set_visible_devices([], "GPU")
    cnn.tf.config.threading.set_intra_op_parallelism_threads(INTRA_THREADS)
    cnn.tf.config.threading.set_inter_op_parallelism_threads(INTER_THREADS)
    frozen, fit, validation = load_freeze()
    results = evaluate_models(frozen, args.archive, validation, verify=True)
    rows = validation
    if args.official_test:
        rows = official_rows(args.archive, [*fit, *validation])
        results = evaluate_models(frozen, args.archive, rows, verify=False)
    save_evaluation(output, results, rows, args.archive, official=args.official_test)
    print(f"Evaluation saved to {output}")


if __name__ == "__main__":
    main()
