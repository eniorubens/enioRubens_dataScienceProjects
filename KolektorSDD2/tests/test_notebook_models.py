"""Synthetic tests for bilingual strip-comparison validation tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kolektorsdd2.evaluation import evaluate_validation, write_scores
from kolektorsdd2.notebook_models import (
    BENCHMARK_RUNS,
    load_strip_comparison_artifacts,
    strip_validation_tables,
)
from kolektorsdd2.splits import create_development_split, save_split

METRIC_KEYS = (
    "average_precision",
    "threshold_rule",
    "confusion",
    "area_cuts",
    "recall_by_area_band",
)


def _manifest() -> list[dict[str, Any]]:
    rows = []
    for index in range(40):
        rows.append(
            {
                "image": f"train/{10000 + index}.png",
                "mask": f"train/{10000 + index}_GT.png",
                "split": "train",
                "label": 0,
                "mask_pixels": 0,
            }
        )
    for index in range(16):
        rows.append(
            {
                "image": f"train/{11000 + index}.png",
                "mask": f"train/{11000 + index}_GT.png",
                "split": "train",
                "label": 1,
                "mask_pixels": (index + 1) * 100,
            }
        )
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _make_strip_fixture(root: Path) -> dict[str, Path]:
    split, fit_rows, val_rows = create_development_split(_manifest())
    split_paths = save_split(split, fit_rows, val_rows, root / "outputs" / "divisao")

    metrics_by_run: dict[str, dict[str, Any]] = {}
    for offset, (_, _, run_id) in enumerate(BENCHMARK_RUNS):
        scores = []
        for index, row in enumerate(val_rows):
            base = 2.0 if row["label"] == 1 else 0.0
            score = base + 0.05 * offset + 0.001 * index
            scores.append({"image": row["image"], "score": score})
        run_dir = root / "outputs" / "experimentos" / run_id
        run_dir.mkdir(parents=True)
        write_scores(run_dir / "escores_validacao.csv", scores)
        metrics = evaluate_validation(scores, val_rows, split.area_terciles)
        metrics.update(
            run_id=run_id,
            split_sha256=split.split_sha256,
            is_smoke=False,
        )
        metrics_by_run[run_id] = metrics
        _write_json(run_dir / "metricas.json", metrics)
        _write_json(run_dir / "limiar.json", metrics["threshold_rule"])

    strips_dir = root / "outputs" / "experimentos" / "cnn_faixas_100e_224x624_h256_o72"
    _write_json(
        strips_dir / "parametros.json",
        {
            "run_id": strips_dir.name,
            "split_sha256": split.split_sha256,
            "fit_ids": list(split.fit_ids),
            "validation_ids": list(split.val_ids),
            "image_size_width_height": [224, 624],
            "strip_width_height": [224, 256],
            "strip_tops": [0, 184, 368],
            "overlap_pixels": 72,
        },
    )

    entries = []
    for index, (_, _, run_id) in enumerate(BENCHMARK_RUNS):
        metrics = metrics_by_run[run_id]
        entries.append(
            {
                "run_id": run_id,
                "latency": {
                    "images": len(val_rows),
                    "median_ms": 1.0 + index,
                    "p95_ms": 1.5 + index,
                },
                "batch_one_max_abs_score_delta": 1e-5,
                **{key: metrics[key] for key in METRIC_KEYS},
            }
        )
    comparison_path = strips_dir / "comparacao_validacao.json"
    _write_json(
        comparison_path,
        {
            "split_sha256": split.split_sha256,
            "batch_size": 1,
            "warmup_images_per_model": 20,
            "timed_scope": "decoded image to scalar score, including preprocessing",
            "models": entries,
        },
    )
    return {
        "split": split_paths["json"],
        "comparison": comparison_path,
        "scores": strips_dir / "escores_validacao.csv",
        "metrics": strips_dir / "metricas.json",
        "parameters": strips_dir / "parametros.json",
        "validation": Path(split_paths["validation"]),
        "run_dir": strips_dir,
    }


def _numbers_in_table(table: str) -> list[str]:
    cells = table.splitlines()[2:]
    numbers = []
    for line in cells:
        for cell in line.strip("|").split("|"):
            numbers.extend(
                token.replace(",", ".")
                for token in cell.strip().split()
                if any(char.isdigit() for char in token)
            )
    return sorted(numbers)


def test_strip_tables_are_localized_and_match_saved_metrics(tmp_path: Path) -> None:
    _make_strip_fixture(tmp_path)
    loaded = load_strip_comparison_artifacts(tmp_path)

    assert loaded["scores_count"] == len(loaded["split"].val_ids)
    assert [name for _, _, name in BENCHMARK_RUNS] == list(loaded["models"])

    pt = strip_validation_tables(tmp_path, "pt_br")["strip_comparison"]
    en = strip_validation_tables(tmp_path, "en_us")["strip_comparison"]
    assert len(pt.splitlines()) == len(en.splitlines()) == 7
    assert "CNN por faixas" in pt
    assert "224 × 256 px por faixa" in pt
    assert "acertos/suporte" in pt
    assert "Strip CNN" in en
    assert "224 × 256 px per strip" in en
    assert "hits/support" in en
    strips = loaded["models"]["cnn_faixas_100e_224x624_h256_o72"]
    confusion = strips["confusion"]
    recall_cell = (
        f"{confusion['tp']}/{confusion['positives']} ({confusion['recall']:.3f})"
    )
    assert recall_cell.replace(".", ",") in pt
    assert recall_cell in en
    median = f"{strips['latency']['median_ms']:.2f}"
    assert median.replace(".", ",") in pt
    assert median in en
    assert _numbers_in_table(pt) == _numbers_in_table(en)
    for line in (*pt.splitlines(), *en.splitlines()):
        assert line.count("|") == 11


def test_strip_validation_rejects_tampered_artifacts(tmp_path: Path) -> None:
    paths = _make_strip_fixture(tmp_path)
    comparison_original = paths["comparison"].read_text(encoding="utf-8")
    scores_original = paths["scores"].read_text(encoding="utf-8")
    parameters_original = paths["parameters"].read_text(encoding="utf-8")

    comparison = json.loads(comparison_original)
    comparison["models"][0]["average_precision"] += 0.01
    _write_json(paths["comparison"], comparison)
    with pytest.raises(ValueError, match="average_precision"):
        load_strip_comparison_artifacts(tmp_path)
    paths["comparison"].write_text(comparison_original, encoding="utf-8")

    comparison = json.loads(comparison_original)
    comparison["warmup_images_per_model"] = 5
    _write_json(paths["comparison"], comparison)
    with pytest.raises(ValueError, match="warmup"):
        load_strip_comparison_artifacts(tmp_path)
    paths["comparison"].write_text(comparison_original, encoding="utf-8")

    lines = scores_original.strip().splitlines()
    paths["scores"].write_text(
        "\n".join([lines[0], *reversed(lines[1:])]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="scores do not match frozen validation IDs"):
        load_strip_comparison_artifacts(tmp_path)
    paths["scores"].write_text(scores_original, encoding="utf-8")

    parameters = json.loads(parameters_original)
    parameters["split_sha256"] = "0" * 64
    _write_json(paths["parameters"], parameters)
    with pytest.raises(ValueError, match="split_sha256"):
        load_strip_comparison_artifacts(tmp_path)
