"""Audit the frozen official test results and render the error-analysis figures."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import textwrap
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import read_image
from .evaluation import apply_threshold, evaluate_with_threshold, validate_threshold_rule
from .splits import DEFAULT_SPLIT_DIR, load_split_manifests

REPORT_PATH = Path("outputs/teste_oficial/avaliacao.json")
PREDICTIONS_DIR = Path("outputs/teste_oficial")
MANIFEST_PATH = Path("outputs/congelamento/manifesto_teste_oficial_v1.json")
MANIFEST_SHA256 = "b4c45282ca4ab05f1f0fdd9fa7f083b0aefdf829193e003459988ef6ad0885ce"
ARCHIVE_PATH = Path("data/raw/KolektorSDD2.zip")
OFFICIAL_IMAGES = 1004
OFFICIAL_POSITIVES = 110
OFFICIAL_NEGATIVES = 894
NEURAL_BATCH_SIZE = 16
LATENCY_BATCH_SIZE = 1
LATENCY_WARMUP_IMAGES = 20
LATENCY_SCOPE = "decoded image to scalar score, including preprocessing"
BASELINE_RUN_ID = "baseline_textura"
CNN_SMALL_RUN_ID = "cnn_100e_96x256"
REFERENCE_RUN_ID = "cnn_100e_160x448"
MOBILENET_RUN_ID = "mobilenet_100e_160x448"
STRIPS_RUN_ID = "cnn_faixas_100e_224x624_h256_o72"
OFFICIAL_RUNS = (
    (BASELINE_RUN_ID, "baseline", "160 × 448", "texture", (160, 448)),
    (CNN_SMALL_RUN_ID, "cnn", "96 × 256", "whole_image", (96, 256)),
    (REFERENCE_RUN_ID, "reference", "160 × 448", "whole_image", (160, 448)),
    (MOBILENET_RUN_ID, "mobilenet", "160 × 448", "whole_image", (160, 448)),
    (STRIPS_RUN_ID, "strips", "224 × 624", "strips", (224, 624)),
)
CASE_SPECS = (
    ("20236", "test/20236.png", "false_negative"),
    ("20624", "test/20624.png", "false_negative"),
    ("20944", "test/20944.png", "false_alarm"),
    ("20769", "test/20769.png", "false_alarm"),
    ("20228", "test/20228.png", "disagreement"),
)
PREDICTION_COLUMNS = ("image", "score", "alert", "label", "mask_pixels", "error")

COLUMNS = {
    "pt_br": {
        "performance": (
            "Modelo",
            "Resolução",
            "AP",
            "Recall",
            "Falsos alarmes (FPR)",
            "VP",
            "FP",
            "VN",
            "FN",
            "Mediana (ms/imagem)",
            "p95 (ms/imagem)",
        ),
        "area": ("Modelo", "Faixa de área (px)", "Suporte", "Acertos", "Recall"),
        "audit": ("Verificação", "Resultado"),
        "case_selection": ("Caso", "ID", "Rótulo", "Área (px)", "Modelos com erro"),
        "case_geometry": ("ID", "Dimensões (largura × altura)", "Área anotada (px)"),
        "case_detail": ("Modelo", "Escore", "Limiar", "Decisão", "Erro"),
        "shared_negatives": ("ID", "Área (px)"),
        "shared_summary": (
            "**Falsos negativos comuns aos cinco modelos:** {negatives} "
            "(áreas entre {minimum} e {maximum} px). "
            "**Falsos alarmes comuns aos cinco modelos:** {positives}."
        ),
        "model_labels": {
            "baseline": "Baseline de textura",
            "cnn": "CNN compacta",
            "reference": "CNN compacta (referência)",
            "mobilenet": "MobileNetV3Small",
            "strips": "CNN por faixas",
        },
        "case_labels": {
            "false_negative": "Falso negativo",
            "false_alarm": "Falso alarme",
            "disagreement": "Discordância",
        },
        "band_labels": ("≤ {c1} px", "> {c1} e ≤ {c2} px", "> {c2} px"),
        "alert": "Alerta",
        "no_alert": "Sem alerta",
        "error_labels": {
            "false_negative": "Falso negativo",
            "false_positive": "Falso alarme",
            "": "Nenhum",
        },
        "audit_rows": {
            "manifest": "Manifesto e arquivos referenciados",
            "partition": "Partição",
            "ids": "IDs",
            "labels": "Rótulos e áreas",
            "metrics": "Métricas e alertas",
            "split": "Divisão de desenvolvimento",
            "latency": "Latência",
            "models": "Modelos",
        },
        "audit_values": {
            "manifest": "SHA-256 do manifesto e dos {count} arquivos referenciados confere",
            "partition": "`official_test` com {total} imagens ({positives} positivas e {negatives} negativas)",
            "ids": "{total} IDs únicos, idênticos nos cinco CSVs",
            "labels": "rótulos e áreas idênticos nos cinco CSVs",
            "metrics": "recalculadas a partir dos escores; zero divergências de métrica ou alerta",
            "split": "hash e três arquivos da divisão conferem",
            "latency": "lote {batch}, {warmup} imagens de aquecimento, escopo documentado",
            "models": "cinco execuções congeladas com limiares e geometrias conferidos",
        },
        "figure": {
            "header": "{image} · {kind} · rótulo {label} · {area} px",
            "original": "Original",
            "overlay": "Máscara oficial sobreposta",
            "overlay_note": "derivada da anotação",
            "crop": "Recorte da região anotada",
            "crop_note": "derivado da anotação",
            "empty_mask": "Máscara oficial vazia (0 px); a figura não localiza a decisão do modelo.",
            "no_contrast": "Sem alteração de contraste; ampliação por interpolação.",
        },
    },
    "en_us": {
        "performance": (
            "Model",
            "Resolution",
            "AP",
            "Recall",
            "False alarms (FPR)",
            "TP",
            "FP",
            "TN",
            "FN",
            "Median (ms/image)",
            "p95 (ms/image)",
        ),
        "area": ("Model", "Area band (px)", "Support", "Hits", "Recall"),
        "audit": ("Check", "Result"),
        "case_selection": ("Case", "ID", "Label", "Area (px)", "Models with error"),
        "case_geometry": ("ID", "Dimensions (width × height)", "Annotated area (px)"),
        "case_detail": ("Model", "Score", "Threshold", "Decision", "Error"),
        "shared_negatives": ("ID", "Area (px)"),
        "shared_summary": (
            "**False negatives shared by all five models:** {negatives} "
            "(areas between {minimum} and {maximum} px). "
            "**False alarms shared by all five models:** {positives}."
        ),
        "model_labels": {
            "baseline": "Texture baseline",
            "cnn": "Compact CNN",
            "reference": "Compact CNN (reference)",
            "mobilenet": "MobileNetV3Small",
            "strips": "Strip CNN",
        },
        "case_labels": {
            "false_negative": "False negative",
            "false_alarm": "False alarm",
            "disagreement": "Disagreement",
        },
        "band_labels": ("≤ {c1} px", "> {c1} to ≤ {c2} px", "> {c2} px"),
        "alert": "Alert",
        "no_alert": "No alert",
        "error_labels": {
            "false_negative": "False negative",
            "false_positive": "False alarm",
            "": "None",
        },
        "audit_rows": {
            "manifest": "Manifest and referenced files",
            "partition": "Partition",
            "ids": "IDs",
            "labels": "Labels and areas",
            "metrics": "Metrics and alerts",
            "split": "Development split",
            "latency": "Latency",
            "models": "Models",
        },
        "audit_values": {
            "manifest": "SHA-256 of the manifest and all {count} referenced files match",
            "partition": "`official_test` with {total} images ({positives} positives and {negatives} negatives)",
            "ids": "{total} unique IDs, identical across the five CSVs",
            "labels": "labels and areas identical across the five CSVs",
            "metrics": "recomputed from scores; zero metric or alert divergences",
            "split": "hash and three split files match",
            "latency": "batch {batch}, {warmup} warm-up images, documented scope",
            "models": "five frozen runs with thresholds and geometries checked",
        },
        "figure": {
            "header": "{image} · {kind} · label {label} · {area} px",
            "original": "Original",
            "overlay": "Official mask overlay",
            "overlay_note": "derived from the annotation",
            "crop": "Annotated region crop",
            "crop_note": "derived from the annotation",
            "empty_mask": "The official mask is empty (0 px); the figure does not localize the model decision.",
            "no_contrast": "No contrast change; enlargement by interpolation.",
        },
    },
}


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"Invalid boolean for {label}: {value!r}")
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for {label}: {value!r}") from exc
    return parsed


def _parse_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"Invalid boolean for {label}: {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid number for {label}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite number for {label}: {value!r}")
    return parsed


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Empty predictions CSV: {path}")
        missing = [column for column in PREDICTION_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Predictions CSV missing columns {missing}: {path}")
        raw_rows = list(reader)

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_rows:
        image = str(raw["image"]).strip()
        if not image:
            raise ValueError(f"Empty image ID in {path}")
        if image in seen:
            raise ValueError(f"Duplicate image ID {image!r} in {path.name}")
        seen.add(image)
        score = _parse_float(raw["score"], f"score[{image}]")
        alert = _parse_int(raw["alert"], f"alert[{image}]")
        label = _parse_int(raw["label"], f"label[{image}]")
        mask_pixels = _parse_int(raw["mask_pixels"], f"mask_pixels[{image}]")
        if alert not in {0, 1} or label not in {0, 1}:
            raise ValueError(f"Invalid alert or label for {image!r}")
        if mask_pixels < 0 or label != int(mask_pixels > 0):
            raise ValueError(f"Label and mask area disagree for {image!r}")
        expected_error = (
            "false_positive" if alert and not label
            else "false_negative" if label and not alert
            else ""
        )
        if str(raw["error"]).strip() != expected_error:
            raise ValueError(f"Stored error disagrees with alert for {image!r}")
        rows.append(
            {
                "image": image,
                "score": score,
                "alert": alert,
                "label": label,
                "mask_pixels": mask_pixels,
                "error": expected_error,
            }
        )
    if not rows:
        raise ValueError(f"Predictions CSV contains no rows: {path}")
    return rows


def _validate_manifest_files(root: Path, manifest: dict[str, Any]) -> int:
    files = [
        *manifest["development_split_files"],
        *(file for model in manifest["models"] for file in model["files"]),
    ]
    for file in files:
        path = root / file["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen artifact: {path}")
        if _sha256(path) != file["sha256"]:
            raise ValueError(f"SHA-256 mismatch for frozen artifact: {path}")
    return len(files)


def _validate_cases(
    predictions: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    reference = predictions[REFERENCE_RUN_ID]
    cases: dict[str, dict[str, Any]] = {}
    for key, image, kind in CASE_SPECS:
        if image not in reference:
            raise ValueError(f"Selected case is missing from the predictions: {image}")
        models = {run_id: predictions[run_id][image] for run_id, *_ in OFFICIAL_RUNS}
        label = reference[image]["label"]
        area = reference[image]["mask_pixels"]
        if kind == "false_negative":
            if label != 1 or any(row["alert"] for row in models.values()):
                raise ValueError(f"Expected a shared false negative for {image}")
        elif kind == "false_alarm":
            if label != 0 or area != 0 or not models[REFERENCE_RUN_ID]["alert"]:
                raise ValueError(f"Expected a false alarm of the reference model for {image}")
            if key == "20769" and not (
                models[CNN_SMALL_RUN_ID]["alert"] and models[STRIPS_RUN_ID]["alert"]
            ):
                raise ValueError("Expected false alarms of the 96 × 256 and strip CNNs")
        elif kind == "disagreement":
            if (
                label != 1
                or models[REFERENCE_RUN_ID]["alert"]
                or not models[MOBILENET_RUN_ID]["alert"]
            ):
                raise ValueError(f"Expected a reference miss recovered by MobileNet for {image}")
        else:
            raise ValueError(f"Unknown case kind: {kind}")
        cases[key] = {
            "image": image,
            "kind": kind,
            "label": label,
            "mask_pixels": area,
            "models": models,
        }

    candidates = [
        (row["mask_pixels"], image)
        for image, row in reference.items()
        if row["label"] == 1
        and not row["alert"]
        and predictions[MOBILENET_RUN_ID][image]["alert"]
    ]
    if not candidates:
        raise ValueError("No positive disagreement between reference and MobileNet was found")
    if min(candidates)[1] != cases["20228"]["image"]:
        raise ValueError("The selected disagreement is not the smallest-area candidate")
    return cases


def load_official_test_artifacts(
    root: Path,
    *,
    report_path: Path = REPORT_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
    manifest_path: Path = MANIFEST_PATH,
    split_dir: Path = DEFAULT_SPLIT_DIR,
    expected_manifest_sha256: str = MANIFEST_SHA256,
) -> dict[str, Any]:
    """Load and cross-check the frozen official test report, predictions, and manifest."""
    manifest_file = root / manifest_path
    report_file = root / report_path
    manifest_hash = _sha256(manifest_file)
    if manifest_hash != expected_manifest_sha256:
        raise ValueError("Freeze manifest SHA-256 does not match the protocol")
    manifest = _read_json(manifest_file)
    report = _read_json(report_file)

    if report.get("partition") != "official_test":
        raise ValueError("The report is not for the official test partition")
    if report.get("freeze_manifest_sha256") != manifest_hash:
        raise ValueError("The report does not reference the current freeze manifest")
    if Path(str(report.get("freeze_manifest"))).as_posix() != manifest_path.as_posix():
        raise ValueError("The report references an unexpected freeze manifest path")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unexpected freeze manifest schema version")
    if report.get("neural_scoring_batch_size") != NEURAL_BATCH_SIZE:
        raise ValueError("Neural scoring batch size differs from the protocol")
    latency_metadata = report.get("latency", {})
    if latency_metadata.get("device") != "CPU":
        raise ValueError("Latency was not measured on CPU")
    if latency_metadata.get("batch_size") != LATENCY_BATCH_SIZE:
        raise ValueError("Latency batch size differs from the protocol")
    if latency_metadata.get("warmup_images") != LATENCY_WARMUP_IMAGES:
        raise ValueError("Latency warm-up differs from the protocol")
    if latency_metadata.get("scope") != LATENCY_SCOPE:
        raise ValueError("Latency scope differs from the protocol")

    split, _, _ = load_split_manifests(root / split_dir)
    if manifest.get("development_split_sha256") != split.split_sha256:
        raise ValueError("Manifest development split hash does not match the frozen split")
    if manifest.get("area_terciles_from_fit") != split.area_terciles:
        raise ValueError("Manifest area cuts do not match the frozen split")
    file_count = _validate_manifest_files(root, manifest)

    manifest_models = {model["run_id"]: model for model in manifest["models"]}
    report_models = {model["run_id"]: model for model in report["models"]}
    expected = {run_id for run_id, *_ in OFFICIAL_RUNS}
    if set(manifest_models) != expected or set(report_models) != expected:
        raise ValueError("The frozen models do not match the five expected runs")
    if len(manifest_models) != len(manifest["models"]) or len(report_models) != len(report["models"]):
        raise ValueError("Duplicate model IDs in the manifest or report")

    development_ids = {Path(image_id).stem for image_id in [*split.fit_ids, *split.val_ids]}
    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    rules: dict[str, dict[str, Any]] = {}
    reference_rows: list[dict[str, Any]] | None = None
    for run_id, _, _, kind, size in OFFICIAL_RUNS:
        manifest_model = manifest_models[run_id]
        report_model = report_models[run_id]
        if manifest_model.get("kind") != kind:
            raise ValueError(f"Unexpected frozen kind for {run_id}")
        if tuple(manifest_model.get("image_width_height", ())) != size:
            raise ValueError(f"Unexpected frozen resolution for {run_id}")
        rule = validate_threshold_rule(manifest_model["threshold_rule"])
        if rule != report_model.get("threshold_rule"):
            raise ValueError(f"Threshold rule disagrees with the report for {run_id}")
        if rule["zero_alerts"] or rule["alert_rule"] != "score >= threshold":
            raise ValueError(f"Unexpected alert rule for {run_id}")

        rows = _read_predictions(root / predictions_dir / run_id / "predicoes.csv")
        if len(rows) != OFFICIAL_IMAGES:
            raise ValueError(f"Unexpected official test size for {run_id}")
        if any(row["image"].startswith("train/") for row in rows):
            raise ValueError(f"Development IDs found in official test predictions for {run_id}")
        if development_ids & {Path(row["image"]).stem for row in rows}:
            raise ValueError(f"Development IDs overlap official test IDs for {run_id}")
        positives = sum(row["label"] for row in rows)
        if positives != OFFICIAL_POSITIVES or len(rows) - positives != OFFICIAL_NEGATIVES:
            raise ValueError(f"Unexpected official class counts for {run_id}")
        if reference_rows is None:
            reference_rows = rows
        else:
            if [row["image"] for row in rows] != [row["image"] for row in reference_rows]:
                raise ValueError(f"Official test IDs differ for {run_id}")
            if any(
                (row["label"], row["mask_pixels"]) != (base["label"], base["mask_pixels"])
                for row, base in zip(rows, reference_rows, strict=True)
            ):
                raise ValueError(f"Labels or areas differ across models for {run_id}")

        score_rows = [{"image": row["image"], "score": row["score"]} for row in rows]
        manifest_rows = [
            {"image": row["image"], "label": row["label"], "mask_pixels": row["mask_pixels"]}
            for row in rows
        ]
        area_cuts = {
            "c1": float(manifest["area_terciles_from_fit"]["c1"]),
            "c2": float(manifest["area_terciles_from_fit"]["c2"]),
        }
        if report_model.get("area_cuts") != area_cuts:
            raise ValueError(f"Reported area cuts disagree with the manifest for {run_id}")
        evaluated = evaluate_with_threshold(score_rows, manifest_rows, rule, area_cuts)
        for key in (
            "average_precision",
            "threshold_rule",
            "confusion",
            "area_cuts",
            "recall_by_area_band",
        ):
            if report_model.get(key) != evaluated[key]:
                raise ValueError(f"Reported {key} disagrees with saved scores for {run_id}")

        alerts = {row["image"]: row["alert"] for row in apply_threshold(score_rows, rule)}
        if any(row["alert"] != alerts[row["image"]] for row in rows):
            raise ValueError(f"Stored alerts disagree with scores for {run_id}")

        latency = report_model.get("latency", {})
        if latency.get("images") != OFFICIAL_IMAGES:
            raise ValueError(f"Latency image count differs for {run_id}")
        median_ms = _parse_float(latency.get("median_ms"), f"median_ms[{run_id}]")
        p95_ms = _parse_float(latency.get("p95_ms"), f"p95_ms[{run_id}]")
        if median_ms < 0 or p95_ms < 0 or median_ms > p95_ms:
            raise ValueError(f"Invalid latency values for {run_id}")

        predictions[run_id] = {row["image"]: row for row in rows}
        rules[run_id] = rule

    cases = _validate_cases(predictions)
    return {
        "root": root,
        "report": report,
        "manifest": manifest,
        "manifest_sha256": manifest_hash,
        "split": split,
        "file_count": file_count,
        "rows": reference_rows,
        "predictions": predictions,
        "rules": rules,
        "report_models": report_models,
        "manifest_models": manifest_models,
        "cases": cases,
    }


def _format_number(value: Any, language: str, decimals: int = 4) -> str:
    if value is None:
        return "—"
    formatted = f"{float(value):.{decimals}f}"
    return formatted.replace(".", ",") if language == "pt_br" else formatted


def _format_int(value: int, language: str) -> str:
    separator = "." if language == "pt_br" else ","
    return f"{value:,}".replace(",", separator)


def _markdown_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    def line(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(values) + " |"

    return "\n".join(
        (line(headers), line(tuple("---" for _ in headers)), *(line(row) for row in rows))
    )


def _performance_table(artifacts: dict[str, Any], language: str) -> str:
    labels = COLUMNS[language]
    rows = []
    for run_id, name_key, resolution, _, _ in OFFICIAL_RUNS:
        model = artifacts["report_models"][run_id]
        confusion = model["confusion"]
        latency = model["latency"]
        rows.append(
            (
                labels["model_labels"][name_key],
                resolution,
                _format_number(model["average_precision"], language),
                f"{confusion['tp']}/{confusion['positives']} "
                f"({_format_number(confusion['recall'], language)})",
                f"{confusion['fp']}/{confusion['negatives']} "
                f"({_format_number(confusion['fpr'] * 100, language, 2)}%)",
                str(confusion["tp"]),
                str(confusion["fp"]),
                str(confusion["tn"]),
                str(confusion["fn"]),
                _format_number(latency["median_ms"], language, 2),
                _format_number(latency["p95_ms"], language, 2),
            )
        )
    return _markdown_table(labels["performance"], rows)


def _area_table(artifacts: dict[str, Any], language: str) -> str:
    labels = COLUMNS[language]
    c1 = _format_int(int(artifacts["split"].area_terciles["c1"]), language)
    c2 = _format_int(int(artifacts["split"].area_terciles["c2"]), language)
    band_labels = tuple(label.format(c1=c1, c2=c2) for label in labels["band_labels"])
    rows = []
    for run_id, name_key, _, _, _ in OFFICIAL_RUNS:
        model = artifacts["report_models"][run_id]
        for band, band_label in zip(model["recall_by_area_band"], band_labels, strict=True):
            rows.append(
                (
                    labels["model_labels"][name_key],
                    band_label,
                    str(band["support"]),
                    str(band["hits"]),
                    _format_number(band["recall"], language),
                )
            )
    return _markdown_table(labels["area"], rows)


def _audit_table(artifacts: dict[str, Any], language: str) -> str:
    labels = COLUMNS[language]
    values = labels["audit_values"]
    rows = [
        (
            labels["audit_rows"]["manifest"],
            values["manifest"].format(count=artifacts["file_count"]),
        ),
        (
            labels["audit_rows"]["partition"],
            values["partition"].format(
                total=_format_int(OFFICIAL_IMAGES, language),
                positives=OFFICIAL_POSITIVES,
                negatives=_format_int(OFFICIAL_NEGATIVES, language),
            ),
        ),
        (
            labels["audit_rows"]["ids"],
            values["ids"].format(total=_format_int(OFFICIAL_IMAGES, language)),
        ),
        (labels["audit_rows"]["labels"], values["labels"]),
        (labels["audit_rows"]["metrics"], values["metrics"]),
        (labels["audit_rows"]["split"], values["split"]),
        (
            labels["audit_rows"]["latency"],
            values["latency"].format(
                batch=LATENCY_BATCH_SIZE, warmup=LATENCY_WARMUP_IMAGES
            ),
        ),
        (labels["audit_rows"]["models"], values["models"]),
    ]
    return _markdown_table(labels["audit"], rows)


def _case_selection_table(artifacts: dict[str, Any], language: str) -> str:
    labels = COLUMNS[language]
    rows = []
    for key, _, _ in CASE_SPECS:
        case = artifacts["cases"][key]
        errors = [
            labels["model_labels"][name_key]
            for run_id, name_key, _, _, _ in OFFICIAL_RUNS
            if case["models"][run_id]["error"]
        ]
        rows.append(
            (
                labels["case_labels"][case["kind"]],
                f"`{case['image']}`",
                str(case["label"]),
                _format_int(case["mask_pixels"], language),
                ", ".join(errors) if errors else "—",
            )
        )
    return _markdown_table(labels["case_selection"], rows)


def _case_detail_table(artifacts: dict[str, Any], language: str, key: str) -> str:
    labels = COLUMNS[language]
    case = artifacts["cases"][key]
    rows = []
    for run_id, name_key, _, _, _ in OFFICIAL_RUNS:
        row = case["models"][run_id]
        decision = labels["alert"] if row["alert"] else labels["no_alert"]
        rows.append(
            (
                f"{labels['model_labels'][name_key]} (`{run_id}`)",
                _format_number(row["score"], language, 4),
                _format_number(artifacts["rules"][run_id]["threshold"], language, 6),
                decision,
                labels["error_labels"][row["error"]],
            )
        )
    return _markdown_table(labels["case_detail"], rows)


def shared_errors(artifacts: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the false negatives and false alarms shared by every frozen model."""
    run_ids = [run_id for run_id, *_ in OFFICIAL_RUNS]
    negatives = [
        artifacts["predictions"][run_ids[0]][row["image"]]
        for row in artifacts["rows"]
        if all(
            artifacts["predictions"][run_id][row["image"]]["label"] == 1
            and not artifacts["predictions"][run_id][row["image"]]["alert"]
            for run_id in run_ids
        )
    ]
    positives = [
        artifacts["predictions"][run_ids[0]][row["image"]]
        for row in artifacts["rows"]
        if all(
            artifacts["predictions"][run_id][row["image"]]["label"] == 0
            and artifacts["predictions"][run_id][row["image"]]["alert"]
            for run_id in run_ids
        )
    ]
    negatives.sort(key=lambda row: (row["mask_pixels"], row["image"]))
    return negatives, positives


def _shared_tables(
    artifacts: dict[str, Any], language: str
) -> tuple[str, str | None]:
    labels = COLUMNS[language]
    negatives, positives = shared_errors(artifacts)
    summary = labels["shared_summary"].format(
        negatives=len(negatives),
        minimum=_format_int(negatives[0]["mask_pixels"], language) if negatives else "—",
        maximum=_format_int(negatives[-1]["mask_pixels"], language) if negatives else "—",
        positives=len(positives),
    )
    table = None
    if negatives:
        rows = [
            (f"`{row['image']}`", _format_int(row["mask_pixels"], language))
            for row in negatives
        ]
        table = _markdown_table(labels["shared_negatives"], rows)
    return summary, table


def official_test_tables(artifacts: dict[str, Any], language: str) -> dict[str, str]:
    """Build the bilingual official-test result and visual-inspection tables."""
    if language not in COLUMNS:
        raise ValueError(f"Unsupported language {language!r}; expected 'pt_br' or 'en_us'")
    shared_summary, shared_negatives = _shared_tables(artifacts, language)
    tables = {
        "performance": _performance_table(artifacts, language),
        "area_bands": _area_table(artifacts, language),
        "audit": _audit_table(artifacts, language),
        "shared_summary": shared_summary,
        "case_selection": _case_selection_table(artifacts, language),
    }
    if shared_negatives is not None:
        tables["shared_negatives"] = shared_negatives
    for key, _, _ in CASE_SPECS:
        tables[f"case_{key}"] = _case_detail_table(artifacts, language, key)
    return tables


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _read_case_pair(archive: ZipFile, case: dict[str, Any]) -> tuple[Image.Image, np.ndarray]:
    image, _ = read_image(archive, case["image"])
    mask, _ = read_image(archive, case["image"].removesuffix(".png") + "_GT.png")
    if image.mode != "RGB":
        raise ValueError(f"Selected image is not RGB: {case['image']}")
    if image.size != mask.size:
        raise ValueError(f"Image and mask dimensions differ for {case['image']}")
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2 or not np.isin(mask_array, (0, 255)).all():
        raise ValueError(f"Unexpected mask values for {case['image']}")
    if int(np.count_nonzero(mask_array)) != case["mask_pixels"]:
        raise ValueError(f"Mask area disagrees with the predictions CSV for {case['image']}")
    return image, mask_array


def _load_case_images(
    artifacts: dict[str, Any], key: str
) -> tuple[Image.Image, np.ndarray]:
    case = artifacts["cases"][key]
    with ZipFile(artifacts["root"] / ARCHIVE_PATH) as archive:
        return _read_case_pair(archive, case)


def case_geometry_table(artifacts: dict[str, Any], language: str) -> str:
    labels = COLUMNS[language]
    rows = []
    with ZipFile(artifacts["root"] / ARCHIVE_PATH) as archive:
        for key, _, _ in CASE_SPECS:
            case = artifacts["cases"][key]
            image, _ = _read_case_pair(archive, case)
            rows.append(
                (
                    f"`{case['image']}`",
                    f"{image.width} × {image.height}",
                    _format_int(case["mask_pixels"], language),
                )
            )
    return _markdown_table(labels["case_geometry"], rows)


def _overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    rgb = np.asarray(image.convert("RGB")).astype(np.float32)
    selected = mask > 0
    rgb[selected] = 0.55 * rgb[selected] + 0.45 * np.array([220, 30, 30])
    return Image.fromarray(rgb.astype(np.uint8), mode="RGB")


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> str:
    average = max(1, draw.textlength("M", font=font))
    return "\n".join(textwrap.wrap(text, width=max(8, int(width / average))))


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    spacing: int = 4,
) -> None:
    left, top, right, bottom = box
    text_box = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing)
    width = text_box[2] - text_box[0]
    height = text_box[3] - text_box[1]
    draw.multiline_text(
        (left + (right - left - width) / 2, top + (bottom - top - height) / 2),
        text,
        font=font,
        fill=fill,
        spacing=spacing,
    )


def render_case_figure(
    artifacts: dict[str, Any], key: str, language: str
) -> Image.Image:
    """Render one selected case from the official archive without altering contrast."""
    if language not in COLUMNS:
        raise ValueError(f"Unsupported language {language!r}; expected 'pt_br' or 'en_us'")
    if key not in artifacts["cases"]:
        raise ValueError(f"Unknown selected case: {key!r}")
    labels = COLUMNS[language]
    figure_labels = labels["figure"]
    case = artifacts["cases"][key]
    image, mask = _load_case_images(artifacts, key)
    overlay = _overlay(image, mask)

    panel_height = 560
    gap = 18
    margin = 20
    caption_height = 58
    font_title = _font(20)
    font_label = _font(17)
    font_note = _font(15)
    title = figure_labels["header"].format(
        image=case["image"],
        kind=labels["case_labels"][case["kind"]],
        label=case["label"],
        area=_format_int(case["mask_pixels"], language),
    )

    def fit_height(source: Image.Image, height: int) -> Image.Image:
        width = max(1, round(source.width * height / source.height))
        return source.resize((width, height), Image.Resampling.LANCZOS)

    original_panel = fit_height(image, panel_height)
    overlay_panel = fit_height(overlay, panel_height)
    panels: list[tuple[Image.Image, str, str]] = [
        (original_panel, figure_labels["original"], "")
    ]

    crop_panel = None
    if case["label"] == 1:
        panels.append(
            (overlay_panel, figure_labels["overlay"], figure_labels["overlay_note"])
        )
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError(f"Positive case has an empty mask: {case['image']}")
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        margin_px = max(12, round(0.6 * max(right - left + 1, bottom - top + 1)))
        box = (
            max(0, left - margin_px),
            max(0, top - margin_px),
            min(image.width, right + 1 + margin_px),
            min(image.height, bottom + 1 + margin_px),
        )
        crop = overlay.crop(box)
        scale = 320 / max(crop.width, crop.height)
        crop = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
        draw = ImageDraw.Draw(crop)
        box_left = (left - box[0]) * scale
        box_top = (top - box[1]) * scale
        box_right = (right + 1 - box[0]) * scale
        box_bottom = (bottom + 1 - box[1]) * scale
        draw.rectangle(
            (box_left, box_top, box_right, box_bottom), outline=(255, 210, 0), width=2
        )
        crop_panel = crop
        panels.append((crop_panel, figure_labels["crop"], figure_labels["crop_note"]))

    draw = ImageDraw.Draw(overlay_panel)
    if case["label"] == 1:
        ys, xs = np.nonzero(mask)
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        scale_x = overlay_panel.width / image.width
        scale_y = overlay_panel.height / image.height
        draw.rectangle(
            (
                left * scale_x,
                top * scale_y,
                (right + 1) * scale_x,
                (bottom + 1) * scale_y,
            ),
            outline=(255, 210, 0),
            width=2,
        )

    x = margin
    for panel, _, _ in panels:
        x += panel.width + gap
    content_width = x - gap - margin
    note_width = max(480, content_width)
    title_text = title
    title_width = draw.textlength(title_text, font=font_title)
    width = max(content_width, note_width, round(title_width)) + 2 * margin
    title_box = draw.multiline_textbbox((0, 0), title_text, font=font_title, spacing=3)
    title_height = title_box[3] - title_box[1]
    header_height = title_height + 20
    group_offset = round((width - 2 * margin - content_width) / 2)
    panel_boxes: list[tuple[int, int, int, int]] = []
    x = margin + group_offset
    for panel, _, _ in panels:
        panel_boxes.append((x, header_height, x + panel.width, header_height + panel.height))
        x += panel.width + gap
    note = (
        figure_labels["empty_mask"]
        if case["label"] == 0
        else figure_labels["no_contrast"]
    )
    note_text = _wrap(draw, note, font_note, note_width)
    note_box = draw.multiline_textbbox((0, 0), note_text, font=font_note, spacing=3)
    note_height = note_box[3] - note_box[1]
    height = header_height + panel_height + caption_height + note_height + margin + 14
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas_draw = ImageDraw.Draw(canvas)
    canvas_draw.multiline_text(
        (margin, 10), title_text, font=font_title, fill=(20, 20, 20), spacing=3
    )

    for (panel, label, sublabel), (left, top, _, _) in zip(panels, panel_boxes, strict=True):
        canvas.paste(panel, (left, top))
        canvas_draw.rectangle(
            (left, top, left + panel.width - 1, top + panel.height - 1),
            outline=(190, 190, 190),
            width=1,
        )
        caption = label if not sublabel else f"{label}\n{sublabel}"
        _draw_centered(
            canvas_draw,
            (left, top + panel.height + 4, left + panel.width, top + panel.height + caption_height),
            caption,
            font_label,
            (30, 30, 30),
        )
    canvas_draw.multiline_text(
        (margin, header_height + panel_height + caption_height + 8),
        note_text,
        font=font_note,
        fill=(70, 70, 70),
        spacing=3,
    )
    return canvas
