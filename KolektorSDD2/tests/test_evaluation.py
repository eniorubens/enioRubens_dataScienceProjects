"""Synthetic tests for the score contract, AP, FPR threshold selection, ties, and bands."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from kolektorsdd2.evaluation import (
    apply_threshold,
    compute_average_precision,
    compute_recall_by_area_band,
    evaluate_validation,
    evaluate_with_threshold,
    join_scores_with_manifest,
    load_threshold_rule,
    read_scores,
    save_threshold_rule,
    select_threshold,
    write_scores,
)


def _build_manifest_and_scores(
    items: list[tuple[str, int, int, float]],
) -> tuple[list[dict], list[dict]]:
    manifest = [
        {"image": img, "label": label, "mask_pixels": area}
        for img, label, area, _ in items
    ]
    scores = [{"image": img, "score": score} for img, _, _, score in items]
    return manifest, scores


def test_score_table_csv_round_trip_and_validation(tmp_path) -> None:
    scores = [
        {"image": "train/10002.png", "score": -0.25},
        {"image": "train/10001.png", "score": 0.9},
    ]
    csv_path = tmp_path / "scores.csv"
    write_scores(csv_path, scores)
    loaded = read_scores(csv_path)
    assert loaded == scores

    with pytest.raises(ValueError, match="Duplicate image IDs"):
        write_scores(
            csv_path,
            [
                {"image": "train/1.png", "score": 0.1},
                {"image": "train/1.png", "score": 0.2},
            ],
        )

    for bad_score in (math.nan, math.inf, -math.inf, "nan", ""):
        with pytest.raises(ValueError):
            join_scores_with_manifest(
                [{"image": "train/1.png", "score": bad_score}],
                [{"image": "train/1.png", "label": 0, "mask_pixels": 0}],
            )
    with pytest.raises(TypeError, match="Invalid boolean"):
        join_scores_with_manifest(
            [{"image": "train/1.png", "score": True}],
            [{"image": "train/1.png", "label": 0, "mask_pixels": 0}],
        )


def test_join_rejects_missing_extra_and_duplicate_ids() -> None:
    manifest = [
        {"image": "train/1.png", "label": 0, "mask_pixels": 0},
        {"image": "train/2.png", "label": 1, "mask_pixels": 120},
    ]

    with pytest.raises(ValueError, match="Missing score IDs"):
        join_scores_with_manifest([{"image": "train/1.png", "score": 0.2}], manifest)

    with pytest.raises(ValueError, match="Unexpected extra score IDs"):
        join_scores_with_manifest(
            [
                {"image": "train/1.png", "score": 0.2},
                {"image": "train/2.png", "score": 0.8},
                {"image": "train/3.png", "score": 0.5},
            ],
            manifest,
        )

    with pytest.raises(ValueError, match="Duplicate image IDs"):
        join_scores_with_manifest(
            [
                {"image": "train/1.png", "score": 0.2},
                {"image": "train/1.png", "score": 0.4},
                {"image": "train/2.png", "score": 0.8},
            ],
            manifest,
        )


def test_average_precision_groups_ties_and_rejects_single_class() -> None:
    labels = [1, 0, 1, 0, 1, 0]
    scores = [0.9, 0.9, 0.5, 0.5, 0.5, 0.1]
    assert compute_average_precision(labels, scores) == pytest.approx(0.5666666666666667)
    assert compute_average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="both classes"):
        compute_average_precision([0, 0, 0], [0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="both classes"):
        compute_average_precision([1, 1], [0.5, 0.9])


def test_average_precision_accepts_numpy_vectors() -> None:
    labels = np.array([1, 0, 1, 0], dtype=np.int64)
    scores = np.array([0.9, 0.9, 0.5, 0.1])
    assert compute_average_precision(labels, scores) == pytest.approx(7 / 12)


def test_validation_accepts_single_pass_iterables() -> None:
    manifest, scores = _build_manifest_and_scores([
        ("train/p.png", 1, 150, 0.9),
        ("train/n.png", 0, 0, 0.1),
    ])
    expected = evaluate_validation(scores, manifest, (100.0, 200.0))
    assert evaluate_validation(iter(scores), iter(manifest), (100.0, 200.0)) == expected


def test_threshold_selection_handles_ties_equality_and_tiebreakers() -> None:
    # 20 negatives allow at most 1 FP under max_fpr=0.05.
    # At score=0.8, 1 positive and 2 negatives are tied: grouping all ties gives FP=2 (FPR=0.10),
    # which violates max_fpr=0.05, so threshold=0.8 must be rejected and threshold=0.9 chosen.
    items = [
        ("train/p1.png", 1, 100, 0.9),
        ("train/p2.png", 1, 200, 0.8),
        ("train/n1.png", 0, 0, 0.8),
        ("train/n2.png", 0, 0, 0.8),
    ] + [(f"train/n_{i}.png", 0, 0, 0.1 * (i % 5)) for i in range(3, 21)]
    manifest, scores = _build_manifest_and_scores(items)

    rule = select_threshold(scores, manifest, max_fpr=0.05)
    assert rule["mode"] == "threshold"
    assert rule["zero_alerts"] is False
    assert rule["threshold"] == pytest.approx(0.9)

    # Exact equality `score == threshold` must trigger an alert.
    preds = {row["image"]: row["alert"] for row in apply_threshold(scores, rule)}
    assert preds["train/p1.png"] == 1
    assert preds["train/p2.png"] == 0
    assert preds["train/n1.png"] == 0

    # Single-class partitions must be rejected for threshold selection.
    with pytest.raises(ValueError, match="both classes"):
        select_threshold(
            [{"image": f"train/n_{i}.png", "score": 0.1} for i in range(5)],
            [{"image": f"train/n_{i}.png", "label": 0, "mask_pixels": 0} for i in range(5)],
        )


def test_threshold_selection_prefers_lower_fpr_then_higher_threshold_and_supports_negative_logits() -> None:
    # 20 negatives -> max 1 FP at 5%.
    # At t=-0.5: TP=2, FP=1 (recall=1.0, fpr=0.05).
    # Wait: make t=-0.2 give TP=2, FP=0 (recall=1.0, fpr=0.0) and t=-0.5 give TP=2, FP=1.
    # Lower FPR (-0.2 with fpr=0.0) must beat -0.5 (fpr=0.05).
    items = [
        ("train/p1.png", 1, 100, -0.1),
        ("train/p2.png", 1, 200, -0.2),
        ("train/n1.png", 0, 0, -0.5),
    ] + [(f"train/n_{i}.png", 0, 0, -1.0 - 0.1 * i) for i in range(2, 21)]
    manifest, scores = _build_manifest_and_scores(items)

    result = evaluate_validation(scores, manifest, {"c1": 150.0, "c2": 300.0}, max_fpr=0.05)
    assert result["threshold_rule"]["threshold"] == pytest.approx(-0.2)
    assert result["confusion"] == {
        "tp": 2,
        "fp": 0,
        "tn": 20,
        "fn": 0,
        "positives": 2,
        "negatives": 20,
        "total": 22,
        "alerts": 2,
        "recall": pytest.approx(1.0),
        "fpr": pytest.approx(0.0),
    }


def test_zero_alerts_case_and_serialization_to_future_data(tmp_path) -> None:
    # 10 negatives -> max_fpr=0.05 allows at most 0 FP.
    # Highest score is a negative (0.95), so every distinct threshold incurs >= 1 FP (FPR >= 0.10).
    # Zero alerts must be selected and serialized explicitly.
    items = [
        ("train/n_top.png", 0, 0, 0.95),
        ("train/p1.png", 1, 100, 0.90),
        ("train/p2.png", 1, 500, 0.80),
    ] + [(f"train/n_{i}.png", 0, 0, 0.1 * i) for i in range(1, 10)]
    manifest, scores = _build_manifest_and_scores(items)

    report = evaluate_validation(scores, manifest, (150.0, 400.0), max_fpr=0.05)
    rule = report["threshold_rule"]
    assert rule == {
        "mode": "zero_alerts",
        "zero_alerts": True,
        "threshold": None,
        "max_fpr": 0.05,
        "alert_rule": "no_alerts",
    }
    assert report["confusion"] == {
        "tp": 0,
        "fp": 0,
        "tn": 10,
        "fn": 2,
        "positives": 2,
        "negatives": 10,
        "total": 12,
        "alerts": 0,
        "recall": 0.0,
        "fpr": 0.0,
    }

    rule_path = tmp_path / "limiar.json"
    save_threshold_rule(rule_path, rule)
    raw_json = rule_path.read_text(encoding="utf-8")
    assert json.loads(raw_json)["threshold"] is None

    reloaded_rule = load_threshold_rule(rule_path)
    # Future scores can exceed validation scores (e.g. 100.0) and must still emit zero alerts.
    future_manifest = [
        {"image": "test/1.png", "label": 1, "mask_pixels": 200},
        {"image": "test/2.png", "label": 0, "mask_pixels": 0},
    ]
    future_scores = [
        {"image": "test/1.png", "score": 100.0},
        {"image": "test/2.png", "score": 50.0},
    ]
    future_eval = evaluate_with_threshold(future_scores, future_manifest, reloaded_rule, (150.0, 400.0))
    assert future_eval["confusion"]["alerts"] == 0
    assert future_eval["confusion"]["tp"] == 0
    assert future_eval["confusion"]["fp"] == 0
    assert future_eval["confusion"]["recall"] == 0.0


def test_recall_by_area_band_handles_boundaries_and_zero_support() -> None:
    joined = [
        {"image": "train/p1.png", "label": 1, "mask_pixels": 100, "score": 0.9},  # <= c1 (hit)
        {"image": "train/p2.png", "label": 1, "mask_pixels": 50, "score": 0.2},   # <= c1 (miss)
        {"image": "train/p3.png", "label": 1, "mask_pixels": 200, "score": 0.8},  # > c1 and <= c2 (hit)
        {"image": "train/n1.png", "label": 0, "mask_pixels": 0, "score": 0.1},
    ]
    rule = {
        "mode": "threshold",
        "zero_alerts": False,
        "threshold": 0.5,
        "max_fpr": 0.05,
        "alert_rule": "score >= threshold",
    }
    bands = compute_recall_by_area_band(joined, rule, {"c1": 100.0, "c2": 200.0})

    assert bands[0]["band"] == "tercil_1"
    assert bands[0]["support"] == 2
    assert bands[0]["hits"] == 1
    assert bands[0]["recall"] == pytest.approx(0.5)

    assert bands[1]["band"] == "tercil_2"
    assert bands[1]["support"] == 1
    assert bands[1]["hits"] == 1
    assert bands[1]["recall"] == pytest.approx(1.0)

    # No positives > 200 -> zero support and None recall.
    assert bands[2]["band"] == "tercil_3"
    assert bands[2]["support"] == 0
    assert bands[2]["hits"] == 0
    assert bands[2]["recall"] is None
