"""Synthetic tests for the official-test audit, tables, and selected-case rendering."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from kolektorsdd2.data import write_csv, write_json
from kolektorsdd2.evaluation import evaluate_with_threshold
from kolektorsdd2.notebook_official_results import (
    CASE_SPECS,
    MANIFEST_PATH,
    OFFICIAL_RUNS,
    REPORT_PATH,
    case_geometry_table,
    load_official_test_artifacts,
    official_test_tables,
    render_case_figure,
)
from kolektorsdd2.splits import create_development_split, save_split

CASE_AREAS = {
    "test/20236.png": ("positive", 367),
    "test/20624.png": ("positive", 4038),
    "test/20228.png": ("positive", 87),
    "test/20944.png": ("negative", 0),
    "test/20769.png": ("negative", 0),
}
CASE_SCORES = {
    "test/20236.png": (0.1, 0.1, 0.1, 0.1, 0.1),
    "test/20624.png": (0.1, 0.1, 0.1, 0.1, 0.1),
    "test/20944.png": (0.1, 0.1, 0.9, 0.9, 0.9),
    "test/20769.png": (0.1, 0.9, 0.9, 0.1, 0.9),
    "test/20228.png": (0.1, 0.1, 0.1, 0.9, 0.9),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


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


def _official_rows() -> list[dict[str, Any]]:
    images = [f"test/{20000 + index:05d}.png" for index in range(1004)]
    positives = [image for image in images if image in CASE_AREAS and CASE_AREAS[image][0] == "positive"]
    for image in images:
        if len(positives) >= 110:
            break
        if image not in positives:
            positives.append(image)
    rows = []
    for index, image in enumerate(images):
        if image in CASE_AREAS:
            label, area = CASE_AREAS[image]
            rows.append({"image": image, "label": int(label == "positive"), "mask_pixels": area})
        elif image in positives:
            rows.append({"image": image, "label": 1, "mask_pixels": 200 + 37 * index})
        else:
            rows.append({"image": image, "label": 0, "mask_pixels": 0})
    return rows


def _write_model_file(root: Path, run_id: str) -> dict[str, str]:
    path = root / "outputs" / "experimentos" / run_id / "modelo.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"frozen {run_id}".encode())
    return {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path)}


def _make_fixture(root: Path) -> dict[str, Path]:
    split, fit_rows, val_rows = create_development_split(_manifest())
    split_paths = save_split(split, fit_rows, val_rows, root / "outputs" / "divisao")
    rows = _official_rows()

    manifest_models = []
    report_models = []
    for index, (run_id, _, _, kind, size) in enumerate(OFFICIAL_RUNS):
        rule = {
            "mode": "threshold",
            "zero_alerts": False,
            "threshold": 0.5,
            "max_fpr": 0.05,
            "alert_rule": "score >= threshold",
        }
        geometry = {}
        if kind == "strips":
            geometry = {
                "strip_width_height": [224, 256],
                "strip_tops": [0, 184, 368],
                "overlap_pixels": 72,
                "aggregation": "maximum of shared strip logits",
            }
        manifest_models.append(
            {
                "run_id": run_id,
                "kind": kind,
                "image_width_height": list(size),
                "threshold_rule": rule,
                "strip_geometry": geometry,
                "files": [_write_model_file(root, run_id)],
            }
        )

        score_rows = []
        prediction_rows = []
        for row in rows:
            score = 0.8 if row["label"] else 0.2
            score += 0.01 * (index - 2)
            if row["image"] in CASE_SCORES:
                score = CASE_SCORES[row["image"]][index]
            alert = int(score >= rule["threshold"])
            error = (
                "false_positive" if alert and not row["label"]
                else "false_negative" if row["label"] and not alert
                else ""
            )
            score_rows.append({"image": row["image"], "score": score})
            prediction_rows.append(
                {
                    "image": row["image"],
                    "score": f"{score:.12f}",
                    "alert": alert,
                    "label": row["label"],
                    "mask_pixels": row["mask_pixels"],
                    "error": error,
                }
            )
        predictions_path = root / "outputs" / "teste_oficial" / run_id / "predicoes.csv"
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(
            predictions_path,
            prediction_rows,
            fields=["image", "score", "alert", "label", "mask_pixels", "error"],
        )
        evaluated = evaluate_with_threshold(
            score_rows, rows, rule, split.area_terciles
        )
        report_models.append(
            {
                "run_id": run_id,
                **evaluated,
                "latency": {
                    "images": len(rows),
                    "median_ms": 1.0 + index,
                    "p95_ms": 1.5 + index,
                },
            }
        )

    split_files = [
        {
            "path": Path(path).relative_to(root).as_posix(),
            "sha256": _sha256(Path(path)),
        }
        for path in (split_paths["json"], split_paths["fit"], split_paths["validation"])
    ]
    manifest = {
        "schema_version": 1,
        "official_test_evaluated": False,
        "development_split_sha256": split.split_sha256,
        "development_split_files": split_files,
        "area_source": "positive mask pixels at original resolution",
        "area_terciles_from_fit": split.area_terciles,
        "models": manifest_models,
    }
    manifest_path = root / MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    report = {
        "partition": "official_test",
        "freeze_manifest": MANIFEST_PATH.as_posix(),
        "freeze_manifest_sha256": _sha256(manifest_path),
        "neural_scoring_batch_size": 16,
        "latency": {
            "device": "CPU",
            "batch_size": 1,
            "warmup_images": 20,
            "scope": "decoded image to scalar score, including preprocessing",
        },
        "models": report_models,
    }
    report_path = root / REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    return {
        "manifest": manifest_path,
        "report": report_path,
        "predictions": root / "outputs" / "teste_oficial" / OFFICIAL_RUNS[2][0] / "predicoes.csv",
        "manifest_sha256": _sha256(manifest_path),
    }


def _numbers_in_table(table: str) -> list[str]:
    values = []
    for line in table.splitlines()[2:]:
        for cell in line.strip("|").split("|"):
            values.extend(
                token.replace(",", ".")
                for token in cell.strip().split()
                if any(character.isdigit() for character in token)
            )
    return sorted(values)


def test_official_tables_are_localized_and_cases_are_selected(tmp_path: Path) -> None:
    paths = _make_fixture(tmp_path)
    artifacts = load_official_test_artifacts(
        tmp_path, expected_manifest_sha256=paths["manifest_sha256"]
    )
    assert len(artifacts["rows"]) == 1004
    assert artifacts["file_count"] == 8
    assert list(artifacts["cases"]) == [key for key, _, _ in CASE_SPECS]

    pt = official_test_tables(artifacts, "pt_br")
    en = official_test_tables(artifacts, "en_us")
    assert len(pt["performance"].splitlines()) == 7
    assert len(pt["area_bands"].splitlines()) == 17
    assert "CNN compacta (referência)" in pt["performance"]
    assert "Compact CNN (reference)" in en["performance"]
    assert "Falso negativo" in pt["case_selection"]
    assert "False negative" in en["case_selection"]
    assert "test/20228.png" in pt["case_selection"]
    assert pt["shared_summary"].startswith(
        "**Falsos negativos comuns aos cinco modelos:** 2"
    )
    assert en["shared_summary"].startswith(
        "**False negatives shared by all five models:** 2"
    )
    assert [line.split("|")[1].strip() for line in pt["shared_negatives"].splitlines()[2:]] == [
        "`test/20236.png`",
        "`test/20624.png`",
    ]
    assert _numbers_in_table(pt["performance"]) == _numbers_in_table(en["performance"])
    assert _numbers_in_table(pt["area_bands"]) == _numbers_in_table(en["area_bands"])
    assert _numbers_in_table(pt["shared_negatives"]) == _numbers_in_table(
        en["shared_negatives"]
    )
    for key in pt:
        assert pt[key].count("|") == en[key].count("|")


def test_official_audit_rejects_tampered_artifacts(tmp_path: Path) -> None:
    paths = _make_fixture(tmp_path)
    artifacts = load_official_test_artifacts(
        tmp_path, expected_manifest_sha256=paths["manifest_sha256"]
    )
    assert artifacts["report"]["partition"] == "official_test"

    prediction_path = paths["predictions"]
    original = prediction_path.read_text(encoding="utf-8")
    lines = original.splitlines()
    header = lines[0]
    first = lines[1].split(",")
    label = int(first[3])
    first[2] = "0" if int(first[2]) else "1"
    first[5] = (
        "false_positive" if first[2] == "1" and not label
        else "false_negative" if label and first[2] == "0"
        else ""
    )
    prediction_path.write_text(
        "\n".join([header, ",".join(first), *lines[2:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="alerts disagree"):
        load_official_test_artifacts(
            tmp_path, expected_manifest_sha256=paths["manifest_sha256"]
        )
    prediction_path.write_text(original, encoding="utf-8")

    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    report["models"][0]["average_precision"] += 0.01
    write_json(paths["report"], report)
    with pytest.raises(ValueError, match="average_precision"):
        load_official_test_artifacts(
            tmp_path, expected_manifest_sha256=paths["manifest_sha256"]
        )


def test_render_and_geometry_validate_masks(tmp_path: Path) -> None:
    paths = _make_fixture(tmp_path)
    artifacts = load_official_test_artifacts(
        tmp_path, expected_manifest_sha256=paths["manifest_sha256"]
    )
    archive_path = tmp_path / "data" / "raw" / "KolektorSDD2.zip"
    archive_path.parent.mkdir(parents=True)

    def write_archive(area_20236: int) -> None:
        with ZipFile(archive_path, "w") as archive:
            for key, _, _ in CASE_SPECS:
                case = artifacts["cases"][key]
                area = area_20236 if key == "20236" else case["mask_pixels"]
                width, height = (40, 100) if key == "20236" else (100, 100)
                image = Image.new("RGB", (width, height), (30, 30, 30))
                mask = np.zeros((height, width), dtype=np.uint8)
                mask.flat[:area] = 255
                image_buffer = io.BytesIO()
                image.save(image_buffer, format="PNG")
                mask_buffer = io.BytesIO()
                Image.fromarray(mask, mode="L").save(mask_buffer, format="PNG")
                archive.writestr(case["image"], image_buffer.getvalue())
                archive.writestr(
                    case["image"].removesuffix(".png") + "_GT.png",
                    mask_buffer.getvalue(),
                )

    write_archive(366)
    with pytest.raises(ValueError, match="Mask area disagrees"):
        case_geometry_table(artifacts, "pt_br")
    with pytest.raises(ValueError, match="Mask area disagrees"):
        render_case_figure(artifacts, "20236", "pt_br")

    write_archive(367)
    geometry = case_geometry_table(artifacts, "pt_br")
    assert len(geometry.splitlines()) == 7
    assert "| `test/20236.png` | 40 × 100 | 367 |" in geometry
    assert "| `test/20624.png` | 100 × 100 | 4.038 |" in geometry
    figure = render_case_figure(artifacts, "20236", "en_us")
    assert isinstance(figure, Image.Image)
    assert figure.width > 500 and figure.height > 500
