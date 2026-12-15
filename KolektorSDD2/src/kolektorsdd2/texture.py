"""Uniform LBP texture baseline with global and height-band histograms and logistic regression.

Geometry and padding treatment:
- Each input image is converted to RGB, resized to 160 x 448 px (width x height) via
  ``kolektorsdd2.data.letterbox`` using bilinear resampling with centered zero padding,
  and then converted to 8-bit grayscale (``"L"``).
- The full 160 x 448 canvas and the three contiguous height bands are preserved. From each
  source image's ``(width, height)``, the occupied rectangle ``[top, top + content_h) x
  [left, left + content_w)`` is derived using the exact ``letterbox`` scaling/centering
  formula.
- Only center pixels whose entire ``R = 1`` neighborhood support lies strictly inside the
  occupied rectangle (rows ``top + 1 .. top + content_h - 2``, cols ``left + 1 ..
  left + content_w - 2``) are marked valid by geometry. Artificial letterbox padding and
  the 1-pixel rim touching that padding are excluded, while real dark pixels inside the
  valid interior remain eligible.
- Four L1-normalized 10-bin uniform LBP histograms (40 features total) are computed over
  valid centers in ``global`` (rows ``0:448``), ``faixa_1`` (rows ``0:150``),
  ``faixa_2`` (rows ``150:299``), and ``faixa_3`` (rows ``299:448``).
"""

from __future__ import annotations

import argparse
import math
import platform
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any
from zipfile import ZipFile

import joblib
import numpy as np
import sklearn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import ARCHIVE, letterbox, read_image, write_json
from .evaluation import (
    DEFAULT_MAX_FPR,
    evaluate_validation,
    save_threshold_rule,
    write_scores,
)
from .splits import DEFAULT_SPLIT_DIR, SEED, load_split_manifests

IMAGE_SIZE = (160, 448)  # (width, height)
LBP_NEIGHBORS = 8
LBP_RADIUS = 1.0
LBP_BINS = LBP_NEIGHBORS + 2  # 0..8 uniform (by bit count) + 9 non-uniform
N_HEIGHT_BANDS = 3
BAND_NAMES = ("global", "faixa_1", "faixa_2", "faixa_3")
DESCRIPTOR_DIM = (1 + N_HEIGHT_BANDS) * LBP_BINS

DEFAULT_EXPERIMENTS_DIR = Path("outputs/experimentos")
DEFAULT_RUN_ID = "baseline_textura"
DEFAULT_SMOKE_RUN_ID = "baseline_textura_smoke"
SMOKE_FIT_LIMIT = 40
SMOKE_VAL_LIMIT = 20

FIXED_LOGREG_PARAMS: dict[str, Any] = {
    "class_weight": "balanced",
    "alpha": 1.0,
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": SEED,
}


def _build_uniform_lut(neighbors: int = LBP_NEIGHBORS) -> np.ndarray:
    """Build the Ojala rotation-invariant uniform (riu2) lookup table for 8-bit LBP codes."""
    lut = np.empty(1 << neighbors, dtype=np.uint8)
    for code in range(1 << neighbors):
        bits = [(code >> p) & 1 for p in range(neighbors)]
        transitions = sum(bits[p] != bits[(p + 1) % neighbors] for p in range(neighbors))
        lut[code] = sum(bits) if transitions <= 2 else neighbors + 1
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lut(LBP_NEIGHBORS)


def height_band_slices(height: int = IMAGE_SIZE[1], n_bands: int = N_HEIGHT_BANDS) -> list[tuple[int, int]]:
    """Compute contiguous row [start, end) slices matching ``numpy.array_split`` along height."""
    if height < n_bands:
        raise ValueError(f"Image height ({height}) must be >= number of bands ({n_bands})")
    base, remainder = divmod(height, n_bands)
    slices: list[tuple[int, int]] = []
    start = 0
    for idx in range(n_bands):
        stop = start + base + (1 if idx < remainder else 0)
        slices.append((start, stop))
        start = stop
    return slices


def letterbox_content_box(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[int, int, int, int]:
    """Compute (left, top, content_width, content_height) matching ``data.letterbox``."""
    source_w, source_h = source_size
    canvas_w, canvas_h = canvas_size
    if source_w <= 0 or source_h <= 0:
        raise ValueError(f"Source image dimensions must be positive, got {source_size}")
    if canvas_w <= 0 or canvas_h <= 0:
        raise ValueError(f"Canvas dimensions must be positive, got {canvas_size}")

    scale = min(canvas_w / source_w, canvas_h / source_h)
    content_w = max(1, round(scale * source_w))
    content_h = max(1, round(scale * source_h))
    left = (canvas_w - content_w) // 2
    top = (canvas_h - content_h) // 2
    return left, top, content_w, content_h


def valid_lbp_mask(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int] = IMAGE_SIZE,
    *,
    radius: float = LBP_RADIUS,
) -> np.ndarray:
    """Mark centers whose full radius neighborhood lies inside the occupied letterbox rectangle."""
    if radius <= 0:
        raise ValueError(f"LBP radius must be positive, got {radius}")
    margin = math.ceil(radius)
    left, top, content_w, content_h = letterbox_content_box(source_size, canvas_size)
    if content_w <= 2 * margin or content_h <= 2 * margin:
        raise ValueError(
            f"Occupied letterbox rectangle ({content_w}x{content_h}) is too small for radius {radius}"
        )

    canvas_w, canvas_h = canvas_size
    mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    mask[top + margin : top + content_h - margin, left + margin : left + content_w - margin] = True
    return mask


def compute_uniform_lbp_map(
    gray_image: np.ndarray,
    *,
    neighbors: int = LBP_NEIGHBORS,
    radius: float = LBP_RADIUS,
) -> np.ndarray:
    """Compute the 2D uniform LBP code map (values in 0..P+1) over the canvas."""
    if gray_image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {gray_image.shape}")
    if neighbors != 8:
        raise ValueError(f"Only 8 neighbors are supported by the fixed lookup table, got {neighbors}")
    if radius <= 0:
        raise ValueError(f"LBP radius must be positive, got {radius}")

    height, width = gray_image.shape
    pad = math.ceil(radius)
    padded = np.pad(gray_image.astype(np.float64), pad, mode="constant", constant_values=0.0)
    center = padded[pad : pad + height, pad : pad + width]

    codes = np.zeros((height, width), dtype=np.uint8)
    for p in range(neighbors):
        angle = 2.0 * math.pi * p / neighbors
        sin_a = math.sin(angle)
        cos_a = math.cos(angle)
        dy = 0.0 if abs(sin_a) < 1e-12 else -radius * sin_a
        dx = 0.0 if abs(cos_a) < 1e-12 else radius * cos_a

        y0 = math.floor(dy)
        x0 = math.floor(dx)
        fy = dy - y0
        fx = dx - x0
        wy0, wy1 = 1.0 - fy, fy
        wx0, wx1 = 1.0 - fx, fx

        neighbor = np.zeros((height, width), dtype=np.float64)
        if wy0 > 0.0 and wx0 > 0.0:
            neighbor += (wy0 * wx0) * padded[pad + y0 : pad + y0 + height, pad + x0 : pad + x0 + width]
        if wy0 > 0.0 and wx1 > 0.0:
            neighbor += (wy0 * wx1) * padded[pad + y0 : pad + y0 + height, pad + x0 + 1 : pad + x0 + 1 + width]
        if wy1 > 0.0 and wx0 > 0.0:
            neighbor += (wy1 * wx0) * padded[pad + y0 + 1 : pad + y0 + 1 + height, pad + x0 : pad + x0 + width]
        if wy1 > 0.0 and wx1 > 0.0:
            neighbor += (wy1 * wx1) * padded[
                pad + y0 + 1 : pad + y0 + 1 + height, pad + x0 + 1 : pad + x0 + 1 + width
            ]

        codes |= ((neighbor >= center - 1e-9).astype(np.uint8) << p)

    return _UNIFORM_LBP_LUT[codes]


def _normalized_histogram(
    codes: np.ndarray,
    valid_mask: np.ndarray | None = None,
    n_bins: int = LBP_BINS,
) -> np.ndarray:
    """Compute an L1-normalized LBP histogram over valid pixels in a 2D code region."""
    if valid_mask is None:
        selected = codes.ravel()
    else:
        if valid_mask.shape != codes.shape:
            raise ValueError(
                f"Valid mask shape {valid_mask.shape} does not match region shape {codes.shape}"
            )
        if valid_mask.dtype != bool:
            raise ValueError(f"Valid mask must be boolean, got dtype {valid_mask.dtype}")
        selected = codes[valid_mask]

    if selected.size == 0:
        raise ValueError("Cannot normalize LBP histogram over an empty valid region")
    counts = np.bincount(selected, minlength=n_bins)[:n_bins].astype(np.float64)
    total = counts.sum()
    return counts / total


def extract_lbp_descriptor(
    gray_image: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract the 40-D global + 3-height-band normalized uniform LBP descriptor."""
    lbp_map = compute_uniform_lbp_map(gray_image)
    height, width = lbp_map.shape
    if valid_mask is None:
        margin = math.ceil(LBP_RADIUS)
        if height <= 2 * margin or width <= 2 * margin:
            raise ValueError(
                f"Gray image shape {gray_image.shape} is too small for radius {LBP_RADIUS}"
            )
        effective_mask = np.zeros(lbp_map.shape, dtype=bool)
        effective_mask[margin:-margin, margin:-margin] = True
    else:
        if valid_mask.shape != lbp_map.shape:
            raise ValueError(
                f"Valid mask shape {valid_mask.shape} does not match image shape {lbp_map.shape}"
            )
        effective_mask = valid_mask

    band_bounds = height_band_slices(height)
    histograms = [_normalized_histogram(lbp_map, effective_mask)]
    for start, stop in band_bounds:
        histograms.append(
            _normalized_histogram(lbp_map[start:stop, :], effective_mask[start:stop, :])
        )
    descriptor = np.concatenate(histograms).astype(np.float64)
    if descriptor.shape != (DESCRIPTOR_DIM,):
        raise ValueError(
            f"Unexpected descriptor shape {descriptor.shape}; expected {(DESCRIPTOR_DIM,)}"
        )
    if not np.isfinite(descriptor).all():
        raise ValueError("Extracted descriptor contains non-finite values")
    return descriptor


def preprocess_for_texture(image: Image.Image, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Resize RGB image via shared letterbox geometry and convert to 8-bit grayscale array."""
    resized = letterbox(image.convert("RGB"), size, Image.Resampling.BILINEAR)
    gray = resized.convert("L")
    array = np.asarray(gray, dtype=np.uint8)
    expected_shape = (size[1], size[0])
    if array.shape != expected_shape:
        raise ValueError(f"Expected preprocessed shape {expected_shape}, got {array.shape}")
    return array


def extract_descriptor_from_image(
    image: Image.Image,
    size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Preprocess an image to 160 x 448 grayscale and return its 40-D valid-region LBP descriptor."""
    valid_mask = valid_lbp_mask(image.size, size, radius=LBP_RADIUS)
    return extract_lbp_descriptor(
        preprocess_for_texture(image, size=size),
        valid_mask=valid_mask,
    )


def extract_features_from_archive(
    archive_path: Path | str,
    rows: Sequence[Mapping[str, Any]],
    *,
    size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Extract ordered feature matrix, binary labels, and ID list directly from the ZIP archive."""
    if not rows:
        raise ValueError("Cannot extract features from an empty row sequence")

    expected_ids = [str(row["image"]) for row in rows]
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Duplicate image IDs provided to feature extraction")

    started = perf_counter()
    descriptors: list[np.ndarray] = []
    labels: list[int] = []
    extracted_ids: list[str] = []

    with ZipFile(archive_path) as archive:
        for row in rows:
            member = str(row["image"])
            image, _ = read_image(archive, member)
            descriptor = extract_descriptor_from_image(image, size=size)
            if descriptor.shape != (DESCRIPTOR_DIM,):
                raise ValueError(
                    f"Descriptor dimension drift on {member!r}: {descriptor.shape} != {(DESCRIPTOR_DIM,)}"
                )
            descriptors.append(descriptor)
            labels.append(int(row["label"]))
            extracted_ids.append(member)

    elapsed = perf_counter() - started
    if extracted_ids != expected_ids:
        raise ValueError("Extracted image ID order does not match manifest row order")

    matrix = np.vstack(descriptors)
    if matrix.shape != (len(rows), DESCRIPTOR_DIM):
        raise ValueError(
            f"Feature matrix shape mismatch: {matrix.shape} != {(len(rows), DESCRIPTOR_DIM)}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values")

    return matrix, np.asarray(labels, dtype=np.int64), extracted_ids, elapsed


def build_estimator(*, tol: float = 1e-4) -> Pipeline:
    """Create the fixed initial StandardScaler + balanced LogisticRegression pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**{**FIXED_LOGREG_PARAMS, "tol": tol})),
        ]
    )


def fit_and_score(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    val_ids: Sequence[str],
    *,
    fit_ids: Sequence[str] | None = None,
    expected_fit_ids: Sequence[str] | None = None,
    expected_val_ids: Sequence[str] | None = None,
    tol: float = 1e-4,
) -> tuple[Pipeline, list[dict[str, Any]], dict[str, float]]:
    """Validate shapes and ID order, fit the balanced logistic model, and score validation."""
    if X_fit.ndim != 2 or X_val.ndim != 2:
        raise ValueError(f"Expected 2D feature matrices, got {X_fit.shape} and {X_val.shape}")
    if X_fit.shape[1] != DESCRIPTOR_DIM or X_val.shape[1] != DESCRIPTOR_DIM:
        raise ValueError(
            f"Expected {DESCRIPTOR_DIM} features, got fit={X_fit.shape[1]}, val={X_val.shape[1]}"
        )
    if X_fit.shape[0] != len(y_fit):
        raise ValueError(f"Fit row mismatch: X_fit={X_fit.shape[0]} vs y_fit={len(y_fit)}")
    if X_val.shape[0] != len(val_ids):
        raise ValueError(f"Validation row mismatch: X_val={X_val.shape[0]} vs val_ids={len(val_ids)}")
    if not np.isfinite(X_fit).all() or not np.isfinite(X_val).all():
        raise ValueError("Feature matrices contain non-finite values")
    if expected_fit_ids is not None and fit_ids is not None and list(fit_ids) != list(expected_fit_ids):
        raise ValueError("Fit ID order mismatch")
    if expected_val_ids is not None and list(val_ids) != list(expected_val_ids):
        raise ValueError("Validation ID order mismatch")

    unique_classes = set(np.asarray(y_fit, dtype=np.int64).tolist())
    if unique_classes != {0, 1}:
        raise ValueError(f"Fit labels must contain both classes 0 and 1, got {sorted(unique_classes)}")

    estimator = build_estimator(tol=tol)
    t_fit_start = perf_counter()
    estimator.fit(X_fit, y_fit)
    fit_seconds = perf_counter() - t_fit_start

    t_pred_start = perf_counter()
    classes = list(estimator.named_steps["classifier"].classes_)
    positive_index = classes.index(1)
    probs = estimator.predict_proba(X_val)[:, positive_index]
    predict_seconds = perf_counter() - t_pred_start

    if not np.isfinite(probs).all():
        raise ValueError("Predicted validation scores contain non-finite values")

    scores = [
        {"image": str(image_id), "score": float(score)}
        for image_id, score in zip(val_ids, probs)
    ]
    return estimator, scores, {
        "fit_model_seconds": fit_seconds,
        "predict_val_seconds": predict_seconds,
    }


def select_stratified_subset(
    rows: Sequence[Mapping[str, Any]],
    limit: int | None,
) -> list[dict[str, Any]]:
    """Select a deterministic stratified subset preserving canonical ID order and both classes."""
    if limit is None or limit >= len(rows):
        return [dict(row) for row in rows]
    if limit < 2:
        raise ValueError(f"Subset limit must be at least 2 to include both classes, got {limit}")

    positives = [dict(row) for row in rows if int(row["label"]) == 1]
    negatives = [dict(row) for row in rows if int(row["label"]) == 0]
    if not positives or not negatives:
        raise ValueError("Rows must contain both positive and negative classes")

    target_pos = round(limit * len(positives) / len(rows))
    n_pos = max(1, min(len(positives), limit - 1, target_pos))
    n_neg = limit - n_pos
    if n_neg > len(negatives):
        n_neg = len(negatives)
        n_pos = min(len(positives), limit - n_neg)

    selected = positives[:n_pos] + negatives[:n_neg]
    selected.sort(key=lambda row: str(row["image"]))
    return selected


def _geometry_metadata() -> dict[str, Any]:
    """Document image geometry, padding treatment, and contiguous band boundaries."""
    band_bounds = height_band_slices(IMAGE_SIZE[1], N_HEIGHT_BANDS)
    return {
        "image_geometry": {
            "width": IMAGE_SIZE[0],
            "height": IMAGE_SIZE[1],
            "resampling": "BILINEAR",
            "color_mode": "L",
            "source_conversion": "RGB -> letterbox -> L",
        },
        "padding_treatment": {
            "letterbox_padding": (
                "Full 160 x 448 canvas and three height bands are preserved, while artificial "
                "letterbox zero-padding is excluded from all LBP histograms using the exact "
                "occupied rectangle [top, top + content_h) x [left, left + content_w) derived "
                "from data.letterbox geometry."
            ),
            "valid_center_support": (
                "Only center pixels whose entire R=1 neighborhood support lies strictly inside "
                "the occupied letterbox rectangle ([top + 1 : top + content_h - 1, "
                "left + 1 : left + content_w - 1]) are counted in global and band histograms; "
                "real dark pixels inside the valid interior remain eligible."
            ),
        },
        "lbp": {
            "neighbors": LBP_NEIGHBORS,
            "radius": LBP_RADIUS,
            "method": "uniform_riu2",
            "bins_per_region": LBP_BINS,
            "normalization": "L1 (probabilities summing to 1.0 per region)",
        },
        "band_geometry": [
            {
                "name": "global",
                "row_start": 0,
                "row_end": IMAGE_SIZE[1],
                "height": IMAGE_SIZE[1],
                "width": IMAGE_SIZE[0],
                "feature_slice": [0, LBP_BINS],
            },
            *[
                {
                    "name": f"faixa_{idx + 1}",
                    "row_start": start,
                    "row_end": stop,
                    "height": stop - start,
                    "width": IMAGE_SIZE[0],
                    "feature_slice": [(idx + 1) * LBP_BINS, (idx + 2) * LBP_BINS],
                }
                for idx, (start, stop) in enumerate(band_bounds)
            ],
        ],
        "descriptor_dim": DESCRIPTOR_DIM,
    }


def _package_versions() -> dict[str, str]:
    """Collect runtime package versions for reproducibility."""
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    for pkg in ("pillow", "scipy", "kolektorsdd2"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    return versions


def run_texture_baseline(
    *,
    archive_path: Path | str = ARCHIVE,
    split_dir: Path | str = DEFAULT_SPLIT_DIR,
    output_root: Path | str = DEFAULT_EXPERIMENTS_DIR,
    run_id: str | None = None,
    max_fpr: float = DEFAULT_MAX_FPR,
    limit_fit: int | None = None,
    limit_val: int | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Run the frozen-split LBP + LogisticRegression texture baseline and save all artifacts."""
    total_start = perf_counter()
    split, all_fit_rows, all_val_rows = load_split_manifests(split_dir)

    fit_rows = select_stratified_subset(all_fit_rows, limit_fit)
    val_rows = select_stratified_subset(all_val_rows, limit_val)
    is_smoke = (limit_fit is not None and limit_fit < len(all_fit_rows)) or (
        limit_val is not None and limit_val < len(all_val_rows)
    )
    resolved_run_id = run_id or (DEFAULT_SMOKE_RUN_ID if is_smoke else DEFAULT_RUN_ID)
    run_dir = Path(output_root) / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    expected_fit_ids = [row["image"] for row in fit_rows]
    expected_val_ids = [row["image"] for row in val_rows]

    X_fit, y_fit, fit_ids, fit_extract_seconds = extract_features_from_archive(
        archive_path, fit_rows, size=IMAGE_SIZE
    )
    X_val, y_val, val_ids, val_extract_seconds = extract_features_from_archive(
        archive_path, val_rows, size=IMAGE_SIZE
    )

    estimator, val_scores, model_timings = fit_and_score(
        X_fit,
        y_fit,
        X_val,
        val_ids,
        fit_ids=fit_ids,
        expected_fit_ids=expected_fit_ids,
        expected_val_ids=expected_val_ids,
        tol=tol,
    )

    eval_report = evaluate_validation(val_scores, val_rows, split.area_terciles, max_fpr=max_fpr)
    total_seconds = perf_counter() - total_start

    timings = {
        "fit_extraction_seconds": fit_extract_seconds,
        "val_extraction_seconds": val_extract_seconds,
        "total_extraction_seconds": fit_extract_seconds + val_extract_seconds,
        **model_timings,
        "total_seconds": total_seconds,
    }

    counts = {
        "fit": {
            "total": len(fit_rows),
            "positives": int(np.sum(y_fit == 1)),
            "negatives": int(np.sum(y_fit == 0)),
        },
        "validation": {
            "total": len(val_rows),
            "positives": int(np.sum(y_val == 1)),
            "negatives": int(np.sum(y_val == 0)),
        },
    }

    parameters_payload = {
        "run_id": resolved_run_id,
        "model_family": "texture_lbp_logreg",
        "is_smoke": is_smoke,
        "split_sha256": split.split_sha256,
        "split_seed": split.seed,
        "archive_path": str(archive_path),
        "split_dir": str(split_dir),
        "max_fpr": float(max_fpr),
        "counts": counts,
        **_geometry_metadata(),
        "estimator": {
            "pipeline": ["StandardScaler", "LogisticRegression"],
            "classifier_params": {**FIXED_LOGREG_PARAMS, "tol": tol},
            "iterations": estimator.named_steps["classifier"].n_iter_.tolist(),
            "score_contract": "positive class probability predict_proba[:, class_1_index]",
        },
        "versions": _package_versions(),
    }

    model_path = run_dir / "modelo.joblib"
    scores_path = run_dir / "escores_validacao.csv"
    threshold_path = run_dir / "limiar.json"
    params_path = run_dir / "parametros.json"
    metrics_path = run_dir / "metricas.json"

    joblib.dump(estimator, model_path)
    write_scores(scores_path, val_scores)
    save_threshold_rule(threshold_path, eval_report["threshold_rule"])
    write_json(params_path, parameters_payload)

    metrics_payload = {
        "run_id": resolved_run_id,
        "split_sha256": split.split_sha256,
        "is_smoke": is_smoke,
        "descriptor_dim": DESCRIPTOR_DIM,
        "fit_id_order_verified": fit_ids == expected_fit_ids,
        "val_id_order_verified": val_ids == expected_val_ids,
        "counts": counts,
        "timings_seconds": timings,
        **eval_report,
    }
    write_json(metrics_path, metrics_payload)

    return {
        "run_id": resolved_run_id,
        "run_dir": str(run_dir),
        "split_sha256": split.split_sha256,
        "artifacts": {
            "parameters": str(params_path),
            "estimator": str(model_path),
            "validation_scores": str(scores_path),
            "threshold_rule": str(threshold_path),
            "metrics": str(metrics_path),
        },
        "metrics": metrics_payload,
    }


def main(argv: Iterable[str] | None = None) -> None:
    """Run the texture baseline via module CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_EXPERIMENTS_DIR)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--max-fpr", type=float, default=DEFAULT_MAX_FPR)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"Run a short stratified subset ({SMOKE_FIT_LIMIT} fit / {SMOKE_VAL_LIMIT} val).",
    )
    parser.add_argument("--limit-fit", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not np.isfinite(args.tol) or args.tol <= 0:
        parser.error("--tol must be finite and positive")

    limit_fit = args.limit_fit if args.limit_fit is not None else (SMOKE_FIT_LIMIT if args.smoke else None)
    limit_val = args.limit_val if args.limit_val is not None else (SMOKE_VAL_LIMIT if args.smoke else None)

    result = run_texture_baseline(
        archive_path=args.archive,
        split_dir=args.split_dir,
        output_root=args.output_root,
        run_id=args.run_id,
        max_fpr=args.max_fpr,
        limit_fit=limit_fit,
        limit_val=limit_val,
        tol=args.tol,
    )
    metrics = result["metrics"]
    confusion = metrics["confusion"]
    print(
        f"Run {result['run_id']} | split={result['split_sha256']} | "
        f"AP={metrics['average_precision']:.4f} | "
        f"recall={confusion['recall']:.4f} | fpr={confusion['fpr']:.4f} | "
        f"extract={metrics['timings_seconds']['total_extraction_seconds']:.3f}s | "
        f"fit={metrics['timings_seconds']['fit_model_seconds']:.3f}s | "
        f"dir={result['run_dir']}"
    )


if __name__ == "__main__":
    main()
