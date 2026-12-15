"""Evaluate image-level defect scores using AP, FPR-constrained threshold selection, and area bands."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .data import write_csv

DEFAULT_MAX_FPR = 0.05
REQUIRED_SCORE_COLUMNS = ("image", "score")
REQUIRED_EVAL_MANIFEST_COLUMNS = ("image", "label", "mask_pixels")


def _parse_finite_float(value: Any, label: str) -> float:
    """Parse a real finite float while rejecting booleans, NaNs, and infinities."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"Invalid boolean value for {label}")
    if value is None:
        raise ValueError(f"Missing value for {label}")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"Empty value for {label}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value for {label}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite value for {label}: {value!r}")
    return parsed


def _parse_int_field(value: Any, field: str, image_id: str) -> int:
    """Parse an integer field while rejecting booleans and malformed values."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"Invalid boolean for {field} on image {image_id!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip()
    if not text:
        raise ValueError(f"Missing {field} value on image {image_id!r}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {field} on image {image_id!r}: {value!r}") from exc


def validate_scores(scores: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Validate an image/score contract iterable and return an image-to-score mapping."""
    score_map: dict[str, float] = {}
    duplicates: set[str] = set()

    for row in scores:
        if not isinstance(row, Mapping):
            raise TypeError("Each score record must be a mapping with 'image' and 'score'")
        missing = [col for col in REQUIRED_SCORE_COLUMNS if col not in row]
        if missing:
            raise ValueError(f"Score record missing required fields {missing}")

        image_id = str(row["image"]).strip()
        if not image_id:
            raise ValueError("Score record has empty image ID")

        score = _parse_finite_float(row["score"], f"score[{image_id!r}]")
        if image_id in score_map:
            duplicates.add(image_id)
            continue
        score_map[image_id] = score

    if duplicates:
        raise ValueError(f"Duplicate image IDs in scores: {sorted(duplicates)}")
    if not score_map:
        raise ValueError("Scores table is empty")

    return score_map


def read_scores(path: Path | str) -> list[dict[str, Any]]:
    """Read and validate a CSV score table with 'image' and 'score' columns."""
    scores_path = Path(path)
    with scores_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Empty scores CSV: {scores_path}")
        missing_cols = [col for col in REQUIRED_SCORE_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Scores CSV missing columns {missing_cols}: {scores_path}")
        raw_rows = list(reader)

    score_map = validate_scores(raw_rows)
    return [{"image": image_id, "score": score} for image_id, score in score_map.items()]


def write_scores(path: Path | str, scores: Iterable[Mapping[str, Any]]) -> None:
    """Validate and write a score table CSV using the canonical 'image,score' contract."""
    score_map = validate_scores(scores)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"image": image_id, "score": score} for image_id, score in score_map.items()]
    write_csv(target, rows, fields=list(REQUIRED_SCORE_COLUMNS))


def join_scores_with_manifest(
    scores: Iterable[Mapping[str, Any]],
    manifest_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Perform a strict 1-to-1 join between score records and an evaluation manifest."""
    score_map = validate_scores(scores)

    manifest_map: dict[str, dict[str, Any]] = {}
    dup_manifest: set[str] = set()
    for raw in manifest_rows:
        missing = [col for col in REQUIRED_EVAL_MANIFEST_COLUMNS if col not in raw]
        if missing:
            raise ValueError(f"Manifest row missing required columns {missing}")
        image_id = str(raw["image"]).strip()
        if not image_id:
            raise ValueError("Manifest row has empty image ID")
        if image_id in manifest_map:
            dup_manifest.add(image_id)
            continue

        label = _parse_int_field(raw["label"], "label", image_id)
        if label not in {0, 1}:
            raise ValueError(f"Invalid label {label!r} for image {image_id!r}; expected 0 or 1")
        mask_pixels = _parse_int_field(raw["mask_pixels"], "mask_pixels", image_id)
        if mask_pixels < 0:
            raise ValueError(f"Negative mask_pixels {mask_pixels} for image {image_id!r}")

        manifest_map[image_id] = {
            "image": image_id,
            "label": label,
            "mask_pixels": mask_pixels,
        }

    if dup_manifest:
        raise ValueError(f"Duplicate image IDs in manifest: {sorted(dup_manifest)}")
    if not manifest_map:
        raise ValueError("Evaluation manifest is empty")

    manifest_ids = set(manifest_map)
    score_ids = set(score_map)
    missing_ids = sorted(manifest_ids - score_ids)
    if missing_ids:
        raise ValueError(
            f"Missing score IDs for {len(missing_ids)} manifest images: {missing_ids[:5]}"
        )
    extra_ids = sorted(score_ids - manifest_ids)
    if extra_ids:
        raise ValueError(
            f"Unexpected extra score IDs not in manifest ({len(extra_ids)}): {extra_ids[:5]}"
        )

    return [
        {
            "image": image_id,
            "score": score_map[image_id],
            "label": manifest_map[image_id]["label"],
            "mask_pixels": manifest_map[image_id]["mask_pixels"],
        }
        for image_id in sorted(manifest_ids)
    ]


def _validate_binary_classes(labels: Sequence[int]) -> tuple[int, int]:
    """Ensure both positive and negative classes are present and return (n_pos, n_neg)."""
    n_pos = sum(1 for label in labels if label == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"Evaluation partition must contain both classes (positives={n_pos}, negatives={n_neg})"
        )
    return n_pos, n_neg


def compute_average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute Average Precision (AP), grouping tied scores at distinct thresholds."""
    if len(labels) != len(scores):
        raise ValueError(f"Length mismatch between labels ({len(labels)}) and scores ({len(scores)})")
    if len(labels) == 0:
        raise ValueError("Cannot compute Average Precision on empty inputs")

    parsed_labels: list[int] = []
    parsed_scores: list[float] = []
    for idx, (label, score) in enumerate(zip(labels, scores)):
        if isinstance(label, (bool, np.bool_)) or label not in {0, 1}:
            raise ValueError(f"Invalid binary label at index {idx}: {label!r}")
        parsed_labels.append(int(label))
        parsed_scores.append(_parse_finite_float(score, f"score[{idx}]"))

    n_pos, _ = _validate_binary_classes(parsed_labels)

    labels_arr = np.asarray(parsed_labels, dtype=np.int64)
    scores_arr = np.asarray(parsed_scores, dtype=np.float64)

    order = np.argsort(-scores_arr, kind="mergesort")
    sorted_scores = scores_arr[order]
    sorted_labels = labels_arr[order]

    # Group ties so each distinct score defines a single precision-recall step.
    group_ends = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0.0, True])
    cum_tp = np.cumsum(sorted_labels)[group_ends]
    cum_fp = np.cumsum(1 - sorted_labels)[group_ends]

    precisions = cum_tp / (cum_tp + cum_fp)
    recalls = cum_tp / n_pos
    prev_recalls = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - prev_recalls) * precisions))


def validate_threshold_rule(rule: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a serialized threshold operating rule."""
    if not isinstance(rule, Mapping):
        raise TypeError("Threshold rule must be a mapping")

    mode = rule.get("mode")
    zero_alerts = rule.get("zero_alerts")
    threshold = rule.get("threshold")
    max_fpr = _parse_finite_float(rule.get("max_fpr", DEFAULT_MAX_FPR), "max_fpr")
    if not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0, 1], got {max_fpr}")

    if not isinstance(zero_alerts, bool):
        raise TypeError(f"zero_alerts must be a boolean, got {zero_alerts!r}")

    if mode == "zero_alerts":
        if not zero_alerts or threshold is not None:
            raise ValueError("zero_alerts rule must have zero_alerts=True and threshold=None")
        return {
            "mode": "zero_alerts",
            "zero_alerts": True,
            "threshold": None,
            "max_fpr": max_fpr,
            "alert_rule": "no_alerts",
        }

    if mode == "threshold":
        if zero_alerts:
            raise ValueError("threshold mode cannot have zero_alerts=True")
        parsed_threshold = _parse_finite_float(threshold, "threshold")
        return {
            "mode": "threshold",
            "zero_alerts": False,
            "threshold": parsed_threshold,
            "max_fpr": max_fpr,
            "alert_rule": "score >= threshold",
        }

    raise ValueError(f"Unsupported threshold rule mode: {mode!r}")


def save_threshold_rule(path: Path | str, rule: Mapping[str, Any]) -> None:
    """Serialize a threshold rule to strict RFC 8259 JSON (without NaN/Infinity)."""
    normalized = validate_threshold_rule(rule)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(normalized, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_threshold_rule(path: Path | str) -> dict[str, Any]:
    """Load and validate a serialized threshold rule from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_threshold_rule(payload)


def select_threshold(
    scores: Iterable[Mapping[str, Any]],
    manifest_rows: Iterable[Mapping[str, Any]],
    *,
    max_fpr: float = DEFAULT_MAX_FPR,
) -> dict[str, Any]:
    """Select an operating threshold under the FPR ceiling, including the zero-alerts option."""
    joined = join_scores_with_manifest(scores, manifest_rows)
    return _select_threshold_from_joined(joined, max_fpr)


def _select_threshold_from_joined(
    joined: Sequence[Mapping[str, Any]], max_fpr: float
) -> dict[str, Any]:
    """Select the operating rule from normalized image, score, and label records."""
    parsed_max_fpr = _parse_finite_float(max_fpr, "max_fpr")
    if not (0.0 <= parsed_max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0, 1], got {parsed_max_fpr}")

    labels = [row["label"] for row in joined]
    n_pos, n_neg = _validate_binary_classes(labels)

    scores_arr = np.asarray([row["score"] for row in joined], dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    order = np.argsort(-scores_arr, kind="mergesort")
    sorted_scores = scores_arr[order]
    sorted_labels = labels_arr[order]

    # Distinct thresholds group all tied scores together because alert is `score >= threshold`.
    group_ends = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0.0, True])
    distinct_thresholds = sorted_scores[group_ends]
    cum_tp = np.cumsum(sorted_labels)[group_ends]
    cum_fp = np.cumsum(1 - sorted_labels)[group_ends]

    # Always include the explicit zero-alerts candidate (TP=0, FP=0, recall=0, FPR=0).
    best_key = (0.0, -0.0, 1, 0.0)
    best_is_zero = True
    best_threshold: float | None = None

    for threshold_val, tp_val, fp_val in zip(distinct_thresholds, cum_tp, cum_fp):
        tp_int = int(tp_val)
        fp_int = int(fp_val)
        fpr = fp_int / n_neg
        if fpr > parsed_max_fpr:
            continue
        recall = tp_int / n_pos
        threshold_float = float(threshold_val)
        # Maximize recall, break ties by lowest FPR, then highest threshold.
        candidate_key = (recall, -fpr, 0, threshold_float)
        if candidate_key > best_key:
            best_key = candidate_key
            best_is_zero = False
            best_threshold = threshold_float

    return validate_threshold_rule(
        {
            "mode": "zero_alerts" if best_is_zero else "threshold",
            "zero_alerts": best_is_zero,
            "threshold": best_threshold,
            "max_fpr": parsed_max_fpr,
            "alert_rule": "no_alerts" if best_is_zero else "score >= threshold",
        }
    )


def apply_threshold(
    scores: Iterable[Mapping[str, Any]],
    threshold_rule: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Apply a serialized threshold rule (or zero-alerts rule) to a score table."""
    rule = validate_threshold_rule(threshold_rule)
    score_map = validate_scores(scores)
    is_zero = rule["zero_alerts"]
    threshold = rule["threshold"]

    predictions: list[dict[str, Any]] = []
    for image_id in sorted(score_map):
        score = score_map[image_id]
        alert = 0 if is_zero else int(score >= threshold)
        predictions.append({"image": image_id, "score": score, "alert": alert})
    return predictions


def compute_confusion_metrics(
    joined_rows: Sequence[Mapping[str, Any]],
    threshold_rule: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute TP, FP, TN, FN, denominators, recall, and FPR for a threshold rule."""
    if not joined_rows:
        raise ValueError("Cannot compute confusion metrics on empty joined rows")
    rule = validate_threshold_rule(threshold_rule)
    is_zero = rule["zero_alerts"]
    threshold = rule["threshold"]

    tp = fp = tn = fn = 0
    for row in joined_rows:
        label = int(row["label"])
        score = float(row["score"])
        alert = False if is_zero else (score >= threshold)
        if label == 1 and alert:
            tp += 1
        elif label == 0 and alert:
            fp += 1
        elif label == 0 and not alert:
            tn += 1
        else:
            fn += 1

    positives = tp + fn
    negatives = tn + fp
    total = positives + negatives
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "positives": positives,
        "negatives": negatives,
        "total": total,
        "alerts": tp + fp,
        "recall": tp / positives if positives > 0 else None,
        "fpr": fp / negatives if negatives > 0 else None,
    }


def _extract_area_cuts(area_terciles: Mapping[str, Any] | tuple[float, float]) -> tuple[float, float]:
    """Extract and validate (c1, c2) area tercile cuts."""
    if isinstance(area_terciles, Mapping):
        if "c1" not in area_terciles or "c2" not in area_terciles:
            raise ValueError("area_terciles mapping must contain 'c1' and 'c2'")
        raw_c1, raw_c2 = area_terciles["c1"], area_terciles["c2"]
    elif isinstance(area_terciles, tuple) and len(area_terciles) == 2:
        raw_c1, raw_c2 = area_terciles
    else:
        raise ValueError("area_terciles must be a {'c1', 'c2'} mapping or a (c1, c2) tuple")

    c1 = _parse_finite_float(raw_c1, "c1")
    c2 = _parse_finite_float(raw_c2, "c2")
    if c1 > c2:
        raise ValueError(f"Invalid area tercile cuts: c1 ({c1}) > c2 ({c2})")
    return c1, c2


def compute_recall_by_area_band(
    joined_rows: Sequence[Mapping[str, Any]],
    threshold_rule: Mapping[str, Any],
    area_terciles: Mapping[str, Any] | tuple[float, float],
) -> list[dict[str, Any]]:
    """Compute positive support, hits, and recall across frozen area tercile bands."""
    rule = validate_threshold_rule(threshold_rule)
    c1, c2 = _extract_area_cuts(area_terciles)
    is_zero = rule["zero_alerts"]
    threshold = rule["threshold"]

    bands = [
        {"band": "tercil_1", "rule": "<= c1", "min_exclusive": None, "max_inclusive": c1},
        {"band": "tercil_2", "rule": "> c1 e <= c2", "min_exclusive": c1, "max_inclusive": c2},
        {"band": "tercil_3", "rule": "> c2", "min_exclusive": c2, "max_inclusive": None},
    ]
    counts = {band["band"]: {"support": 0, "hits": 0} for band in bands}

    for row in joined_rows:
        if int(row["label"]) != 1:
            continue
        area = int(row["mask_pixels"])
        alert = False if is_zero else (float(row["score"]) >= threshold)
        if area <= c1:
            band_key = "tercil_1"
        elif area <= c2:
            band_key = "tercil_2"
        else:
            band_key = "tercil_3"
        counts[band_key]["support"] += 1
        if alert:
            counts[band_key]["hits"] += 1

    results: list[dict[str, Any]] = []
    for band in bands:
        support = counts[band["band"]]["support"]
        hits = counts[band["band"]]["hits"]
        results.append(
            {
                **band,
                "support": support,
                "hits": hits,
                "recall": hits / support if support > 0 else None,
            }
        )
    return results


def evaluate_with_threshold(
    scores: Iterable[Mapping[str, Any]],
    manifest_rows: Iterable[Mapping[str, Any]],
    threshold_rule: Mapping[str, Any],
    area_terciles: Mapping[str, Any] | tuple[float, float],
) -> dict[str, Any]:
    """Evaluate a score table against a manifest using an already-selected threshold rule."""
    joined = join_scores_with_manifest(scores, manifest_rows)
    return _evaluate_joined(joined, threshold_rule, area_terciles)


def _evaluate_joined(
    joined: Sequence[Mapping[str, Any]],
    threshold_rule: Mapping[str, Any],
    area_terciles: Mapping[str, Any] | tuple[float, float],
) -> dict[str, Any]:
    """Calculate the complete evaluation from a single validated join."""
    labels = [row["label"] for row in joined]
    score_values = [row["score"] for row in joined]

    ap = compute_average_precision(labels, score_values)
    rule = validate_threshold_rule(threshold_rule)
    confusion = compute_confusion_metrics(joined, rule)
    c1, c2 = _extract_area_cuts(area_terciles)
    area_bands = compute_recall_by_area_band(joined, rule, (c1, c2))

    return {
        "average_precision": ap,
        "threshold_rule": rule,
        "confusion": confusion,
        "area_cuts": {"c1": c1, "c2": c2},
        "recall_by_area_band": area_bands,
    }


def evaluate_validation(
    scores: Iterable[Mapping[str, Any]],
    manifest_rows: Iterable[Mapping[str, Any]],
    area_terciles: Mapping[str, Any] | tuple[float, float],
    *,
    max_fpr: float = DEFAULT_MAX_FPR,
) -> dict[str, Any]:
    """Select the FPR-constrained operating point on validation and compute all metrics."""
    joined = join_scores_with_manifest(scores, manifest_rows)
    rule = _select_threshold_from_joined(joined, max_fpr)
    return _evaluate_joined(joined, rule, area_terciles)
