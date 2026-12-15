"""Build bilingual validation tables for the models-and-validation notebooks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .evaluation import evaluate_validation, read_scores
from .splits import DEFAULT_SPLIT_DIR, DevelopmentSplit, load_split_manifests

BASELINE_RUN_ID = "baseline_textura"
BASELINE_RUN_DIR = Path("outputs/experimentos") / BASELINE_RUN_ID
STRIPS_RUN_ID = "cnn_faixas_100e_224x624_h256_o72"
STRIPS_RUN_DIR = Path("outputs/experimentos") / STRIPS_RUN_ID
BENCHMARK_WARMUP_IMAGES = 20
BENCHMARK_BATCH_SIZE = 1
BENCHMARK_TIMED_SCOPE = "decoded image to scalar score, including preprocessing"
BENCHMARK_RUNS = (
    ("baseline_name", "160 × 448", BASELINE_RUN_ID),
    ("cnn_name", "96 × 256", "cnn_100e_96x256"),
    ("cnn_name", "160 × 448", "cnn_100e_160x448"),
    ("mobilenet_name", "160 × 448", "mobilenet_100e_160x448"),
    ("strips_name", None, STRIPS_RUN_ID),
)

COLUMNS: dict[str, dict[str, Any]] = {
    "pt_br": {
        "configuration": ("Componente", "Valor"),
        "validation_metrics": (
            "Modelo",
            "Resolução",
            "AP",
            "Limiar",
            "Recall",
            "FPR",
            "TP",
            "FP",
            "TN",
            "FN",
            "Alertas",
        ),
        "timings": ("Etapa", "Tempo (s)"),
        "area_bands": ("Faixa de área (px)", "Suporte", "Acertos", "Recall"),
        "config_rows": {
            "run_id": "Execução",
            "split_sha256": "SHA-256 do split",
            "partitions": "Partições (ajuste / validação)",
            "geometry": "Geometria da entrada",
            "lbp": "Descritor LBP",
            "padding": "Controle de preenchimento",
            "bands": "Regiões dos histogramas",
            "estimator": "Classificador",
        },
        "timing_rows": {
            "fit_extraction_seconds": "Extração LBP no ajuste",
            "val_extraction_seconds": "Extração LBP na validação",
            "total_extraction_seconds": "Extração total (ajuste + validação)",
            "fit_model_seconds": "Ajuste da regressão logística",
            "predict_val_seconds": "Predição na validação",
            "total_seconds": "Tempo total da rodada",
        },
        "baseline_name": "Baseline de textura (LBP + Reg. Logística)",
        "cnn_name": "CNN compacta",
        "mobilenet_name": "MobileNetV3Small (base congelada)",
        "strips_name": "CNN por faixas",
        "strips_resolution": "{w} × {h} px por faixa",
        "strip_comparison": (
            "Modelo",
            "Resolução",
            "AP",
            "Recall",
            "Falsos alarmes (FPR)",
            "≤ {c1} px (acertos/suporte)",
            "> {c1} e ≤ {c2} px (acertos/suporte)",
            "> {c2} px (acertos/suporte)",
            "Mediana (ms)",
            "p95 (ms)",
        ),
        "band_labels": {
            "<= c1": "≤ {c1} px",
            "> c1 e <= c2": "> {c1} e ≤ {c2} px",
            "> c2": "> {c2} px",
        },
        "geometry_value": "{w} × {h} px, RGB → letterbox bilinear → tons de cinza (L)",
        "lbp_value": "Uniforme (P={p}, R={r}, riu2, {bins} bins, normalização L1)",
        "padding_value": (
            "Preenchimento excluído; centros válidos somente com vizinhança R=1 "
            "inteira no retângulo da imagem ({dim} variáveis)"
        ),
        "bands_value": "Global (0:448) e 3 faixas contíguas (0:150, 150:299, 299:448)",
        "estimator_value": (
            "StandardScaler + LogisticRegression(class_weight='balanced', alpha={alpha})"
        ),
        "partitions_value": (
            "{fit_total} ({fit_pos}+ / {fit_neg}-) · {val_total} ({val_pos}+ / {val_neg}-)"
        ),
    },
    "en_us": {
        "configuration": ("Component", "Value"),
        "validation_metrics": (
            "Model",
            "Resolution",
            "AP",
            "Threshold",
            "Recall",
            "FPR",
            "TP",
            "FP",
            "TN",
            "FN",
            "Alerts",
        ),
        "timings": ("Stage", "Time (s)"),
        "area_bands": ("Area band (px)", "Support", "Hits", "Recall"),
        "config_rows": {
            "run_id": "Run ID",
            "split_sha256": "Split SHA-256",
            "partitions": "Partitions (fit / validation)",
            "geometry": "Input geometry",
            "lbp": "LBP descriptor",
            "padding": "Padding control",
            "bands": "Histogram regions",
            "estimator": "Classifier",
        },
        "timing_rows": {
            "fit_extraction_seconds": "LBP extraction (fit)",
            "val_extraction_seconds": "LBP extraction (validation)",
            "total_extraction_seconds": "Total extraction (fit + validation)",
            "fit_model_seconds": "Logistic regression fit",
            "predict_val_seconds": "Validation prediction",
            "total_seconds": "Total run time",
        },
        "baseline_name": "Texture baseline (LBP + Logistic Reg.)",
        "cnn_name": "Compact CNN",
        "mobilenet_name": "MobileNetV3Small (frozen base)",
        "strips_name": "Strip CNN",
        "strips_resolution": "{w} × {h} px per strip",
        "strip_comparison": (
            "Model",
            "Resolution",
            "AP",
            "Recall",
            "False alarms (FPR)",
            "≤ {c1} px (hits/support)",
            "> {c1} to ≤ {c2} px (hits/support)",
            "> {c2} px (hits/support)",
            "Median (ms)",
            "p95 (ms)",
        ),
        "band_labels": {
            "<= c1": "≤ {c1} px",
            "> c1 e <= c2": "> {c1} to ≤ {c2} px",
            "> c2": "> {c2} px",
        },
        "geometry_value": "{w} × {h} px, RGB → bilinear letterbox → grayscale (L)",
        "lbp_value": "Uniform (P={p}, R={r}, riu2, {bins} bins, L1 normalized)",
        "padding_value": (
            "Artificial padding excluded; centers counted only when full R=1 neighborhood "
            "lies inside occupied image rectangle ({dim} features)"
        ),
        "bands_value": "Global (0:448) and 3 contiguous height bands (0:150, 150:299, 299:448)",
        "estimator_value": (
            "StandardScaler + LogisticRegression(class_weight='balanced', alpha={alpha})"
        ),
        "partitions_value": (
            "{fit_total} ({fit_pos}+ / {fit_neg}-) · {val_total} ({val_pos}+ / {val_neg}-)"
        ),
    },
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_number(value: Any, language: str, decimals: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (bool, int)):
        return str(value)
    if isinstance(value, float):
        formatted = f"{value:.{decimals}f}"
        return formatted.replace(".", ",") if language == "pt_br" else formatted
    return str(value)


def _format_int(value: float, language: str) -> str:
    sep = "." if language == "pt_br" else ","
    return f"{round(value):,}".replace(",", sep)


def _markdown_table(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
) -> str:
    def render_line(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(values) + " |"

    return "\n".join(
        (
            render_line(headers),
            render_line(tuple("---" for _ in headers)),
            *(render_line(row) for row in rows),
        )
    )


def load_validated_baseline_artifacts(
    root: Path,
    run_dir: Path = BASELINE_RUN_DIR,
    split_dir: Path = DEFAULT_SPLIT_DIR,
) -> dict[str, Any]:
    """Load saved baseline validation artifacts and verify alignment with the frozen split."""
    split, _, _ = load_split_manifests(root / split_dir)
    experiment_dir = root / run_dir
    params = _read_json(experiment_dir / "parametros.json")
    metrics = _read_json(experiment_dir / "metricas.json")
    threshold_rule = _read_json(experiment_dir / "limiar.json")
    scores = read_scores(experiment_dir / "escores_validacao.csv")

    if params["split_sha256"] != split.split_sha256:
        raise ValueError("parametros.json split_sha256 does not match frozen split")
    if metrics["split_sha256"] != split.split_sha256:
        raise ValueError("metricas.json split_sha256 does not match frozen split")
    if metrics["threshold_rule"] != threshold_rule:
        raise ValueError("metricas.json threshold_rule disagrees with limiar.json")
    if [row["image"] for row in scores] != list(split.val_ids):
        raise ValueError("escores_validacao.csv IDs do not match frozen validation IDs")

    return {
        "split": split,
        "parameters": params,
        "metrics": metrics,
        "threshold_rule": threshold_rule,
        "scores_count": len(scores),
    }


NEURAL_RUNS = (
    ("mobilenet_name", "160 × 448", "mobilenet_100e_160x448"),
    ("cnn_name", "160 × 448", "cnn_100e_160x448"),
    ("cnn_name", "96 × 256", "cnn_100e_96x256"),
)
CHECKPOINTS = (10, 25, 50, 75, 100)


def _comparison_tables(
    root: Path, split_dir: Path, language: str, baseline_run: Path, baseline: dict[str, Any]
) -> tuple[str, str, str]:
    """Compare saved checkpoints, using the frozen validation manifest as the reference."""
    split, _, val_rows = load_split_manifests(root / split_dir)
    labels = COLUMNS[language]
    pt = language == "pt_br"
    headers = (
        "Modelo" if pt else "Model",
        "Resolução" if pt else "Resolution",
        "Época / tolerância" if pt else "Epoch / tolerance",
        "AP", "Recall", "Falsos alarmes (FPR)" if pt else "False alarms (FPR)",
        "Menor" if pt else "Small",
        "Média" if pt else "Medium",
        "Maior" if pt else "Large",
    )

    def number(value: float, decimals: int = 4) -> str:
        return _format_number(value, language, decimals=decimals)

    def row(name: str, size: str, setting: str, metrics: dict[str, Any]) -> tuple[str, ...]:
        confusion = metrics["confusion"]
        return (
            name, size, setting, number(metrics["average_precision"]),
            f"{confusion['tp']}/{confusion['positives']} ({number(confusion['recall'], 3)})",
            f"{confusion['fp']}/{confusion['negatives']} ({number(confusion['fpr'] * 100, 2)}%)",
            *(f"{band['hits']}/{band['support']}" for band in metrics["recall_by_area_band"]),
        )

    comparisons = []
    checkpoints = []
    costs = []
    for name_key, size, run_id in NEURAL_RUNS:
        folder = root / "outputs" / "experimentos" / run_id
        params = _read_json(folder / "parametros.json")
        if params["split_sha256"] != split.split_sha256 or tuple(params["validation_ids"]) != split.val_ids:
            raise ValueError(f"{run_id} parameters do not match frozen validation split")
        name = labels[name_key]
        for epoch in CHECKPOINTS:
            snapshot = folder / "checkpoints" / f"epoch_{epoch:03d}"
            metrics = _read_json(snapshot / "metricas.json")
            scores = read_scores(snapshot / "escores_validacao.csv")
            if (metrics["split_sha256"] != split.split_sha256 or metrics["epoch"] != epoch
                    or tuple(score["image"] for score in scores) != split.val_ids):
                raise ValueError(f"{run_id} epoch {epoch} does not match frozen validation split")
            evaluated = evaluate_validation(scores, val_rows, split.area_terciles)
            if any(metrics[key] != value for key, value in evaluated.items()):
                raise ValueError(f"{run_id} epoch {epoch} metrics disagree with saved scores")
            results = row(name, size, str(epoch), metrics)
            if epoch == 100:
                comparisons.append(results)
            checkpoints.append(results)
        costs.append((
            name, size, "100", "Treino" if pt else "Training",
            number(params["fit_seconds"], 2),
        ))

    tolerance_run = baseline_run.with_name("baseline_textura_tol_1e-8")
    tighter = load_validated_baseline_artifacts(root, run_dir=tolerance_run, split_dir=split_dir)
    baseline_rows = []
    for setting, result in (("1e-4", baseline), ("1e-8", tighter)):
        name = labels["baseline_name"]
        baseline_rows.append(row(name, "160 × 448", setting, result["metrics"]))
        times = result["metrics"]["timings_seconds"]
        costs.extend((
            (name, "160 × 448", setting, "Extração LBP" if pt else "LBP extraction",
             number(times["total_extraction_seconds"], 3)),
            (name, "160 × 448", setting, "Ajuste L-BFGS" if pt else "L-BFGS fitting",
             number(times["fit_model_seconds"], 3)),
        ))
    cost_headers = (*headers[:3], "Fase" if pt else "Phase", "Tempo (s)" if pt else "Time (s)")
    return (
        _markdown_table(headers, [*baseline_rows, *comparisons]),
        _markdown_table(headers, checkpoints),
        _markdown_table(cost_headers, costs),
    )


def _is_finite_nonnegative(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value >= 0


def _validate_round_metrics(
    experiment_dir: Path,
    split: DevelopmentSplit,
    val_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    metrics = _read_json(experiment_dir / "metricas.json")
    scores = read_scores(experiment_dir / "escores_validacao.csv")
    if metrics["split_sha256"] != split.split_sha256:
        raise ValueError(f"{experiment_dir.name} metricas.json split_sha256 mismatch")
    if metrics.get("run_id") != experiment_dir.name:
        raise ValueError(f"{experiment_dir.name} metricas.json run_id mismatch")
    if metrics.get("is_smoke", False):
        raise ValueError(f"{experiment_dir.name} is a smoke run")
    if tuple(score["image"] for score in scores) != split.val_ids:
        raise ValueError(f"{experiment_dir.name} scores do not match frozen validation IDs")
    evaluated = evaluate_validation(scores, val_rows, split.area_terciles)
    if any(metrics[key] != value for key, value in evaluated.items()):
        raise ValueError(f"{experiment_dir.name} metrics disagree with saved scores")
    return metrics, len(scores)


def _validate_strip_geometry(parameters: dict[str, Any]) -> None:
    screen = parameters["image_size_width_height"]
    strip = parameters["strip_width_height"]
    tops = parameters["strip_tops"]
    if len(screen) != 2 or len(strip) != 2 or not tops:
        raise ValueError("Strips parameters do not define screen and strip geometry")
    if strip[0] != screen[0] or max(tops) + strip[1] != screen[1]:
        raise ValueError("Strips parameters geometry is inconsistent")
    steps = [second - first for first, second in zip(tops, tops[1:])]
    if any(step <= 0 for step in steps):
        raise ValueError("Strips parameters tops must be strictly increasing")
    if any(strip[1] - step != parameters["overlap_pixels"] for step in steps):
        raise ValueError("Strips parameters overlap does not match strip tops")


def load_strip_comparison_artifacts(
    root: Path,
    run_dir: Path = STRIPS_RUN_DIR,
    split_dir: Path = DEFAULT_SPLIT_DIR,
) -> dict[str, Any]:
    """Load strip validation artifacts and verify metrics and benchmark consistency."""
    split, _, val_rows = load_split_manifests(root / split_dir)
    experiment_dir = root / run_dir
    parameters = _read_json(experiment_dir / "parametros.json")
    threshold_rule = _read_json(experiment_dir / "limiar.json")
    comparison = _read_json(experiment_dir / "comparacao_validacao.json")
    metrics, scores_count = _validate_round_metrics(experiment_dir, split, val_rows)

    if parameters["split_sha256"] != split.split_sha256:
        raise ValueError("Strips parametros.json split_sha256 does not match frozen split")
    if parameters.get("run_id") != experiment_dir.name:
        raise ValueError("Strips parametros.json run_id does not match run directory")
    if tuple(parameters["fit_ids"]) != split.fit_ids:
        raise ValueError("Strips parametros.json fit IDs do not match frozen split")
    if tuple(parameters["validation_ids"]) != split.val_ids:
        raise ValueError("Strips parametros.json validation IDs do not match frozen split")
    if metrics["threshold_rule"] != threshold_rule:
        raise ValueError("Strips metricas.json threshold_rule disagrees with limiar.json")
    _validate_strip_geometry(parameters)

    if comparison.get("split_sha256") != split.split_sha256:
        raise ValueError("comparacao_validacao.json split_sha256 does not match frozen split")
    if comparison.get("batch_size") != BENCHMARK_BATCH_SIZE:
        raise ValueError("comparacao_validacao.json batch_size does not match benchmark")
    if comparison.get("warmup_images_per_model") != BENCHMARK_WARMUP_IMAGES:
        raise ValueError("comparacao_validacao.json warmup does not match benchmark")
    if comparison.get("timed_scope") != BENCHMARK_TIMED_SCOPE:
        raise ValueError("comparacao_validacao.json timed_scope does not match benchmark")

    entries = comparison.get("models")
    if not isinstance(entries, list):
        raise ValueError("comparacao_validacao.json models must be a list")
    entries_by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        run_id = entry.get("run_id")
        if run_id in entries_by_id:
            raise ValueError(f"Duplicate comparison model {run_id!r}")
        entries_by_id[run_id] = entry
    expected_ids = {run_id for _, _, run_id in BENCHMARK_RUNS}
    if set(entries_by_id) != expected_ids:
        raise ValueError("comparison models do not match the five expected runs")

    models: dict[str, dict[str, Any]] = {}
    for _, _, run_id in BENCHMARK_RUNS:
        if run_id == STRIPS_RUN_ID:
            round_metrics = metrics
        else:
            round_dir = root / "outputs" / "experimentos" / run_id
            round_metrics, _ = _validate_round_metrics(round_dir, split, val_rows)
        entry = entries_by_id[run_id]
        for key in (
            "average_precision",
            "threshold_rule",
            "confusion",
            "area_cuts",
            "recall_by_area_band",
        ):
            if entry.get(key) != round_metrics[key]:
                raise ValueError(f"Comparison {key} disagrees with artifacts for {run_id}")
        latency = entry.get("latency")
        if not isinstance(latency, dict):
            raise ValueError(f"Comparison latency is missing for {run_id}")
        if latency.get("images") != split.sizes["validation"]:
            raise ValueError(f"Comparison latency image count disagrees for {run_id}")
        median_ms = latency.get("median_ms")
        p95_ms = latency.get("p95_ms")
        if not _is_finite_nonnegative(median_ms) or not _is_finite_nonnegative(p95_ms):
            raise ValueError(f"Comparison latency values are invalid for {run_id}")
        if median_ms > p95_ms:
            raise ValueError(f"Comparison median latency exceeds p95 for {run_id}")
        delta = entry.get("batch_one_max_abs_score_delta")
        if not _is_finite_nonnegative(delta):
            raise ValueError(f"Comparison score delta is invalid for {run_id}")
        models[run_id] = entry

    return {
        "split": split,
        "parameters": parameters,
        "metrics": metrics,
        "threshold_rule": threshold_rule,
        "scores_count": scores_count,
        "comparison": comparison,
        "models": models,
    }


def _strip_comparison_table(language: str, loaded: dict[str, Any]) -> str:
    labels = COLUMNS[language]
    metrics = loaded["metrics"]
    c1_str = _format_int(metrics["area_cuts"]["c1"], language)
    c2_str = _format_int(metrics["area_cuts"]["c2"], language)
    headers = tuple(
        header.format(c1=c1_str, c2=c2_str) for header in labels["strip_comparison"]
    )

    def number(value: float, decimals: int = 4) -> str:
        return _format_number(value, language, decimals=decimals)

    strip_width, strip_height = loaded["parameters"]["strip_width_height"]
    rows = []
    for name_key, resolution, run_id in BENCHMARK_RUNS:
        entry = loaded["models"][run_id]
        confusion = entry["confusion"]
        latency = entry["latency"]
        if resolution is None:
            resolution = labels["strips_resolution"].format(
                w=strip_width, h=strip_height
            )
        rows.append(
            (
                labels[name_key],
                resolution,
                number(entry["average_precision"]),
                f"{confusion['tp']}/{confusion['positives']} "
                f"({number(confusion['recall'], 3)})",
                f"{confusion['fp']}/{confusion['negatives']} "
                f"({number(confusion['fpr'] * 100, 2)}%)",
                *(
                    f"{band['hits']}/{band['support']}"
                    for band in entry["recall_by_area_band"]
                ),
                number(latency["median_ms"], 2),
                number(latency["p95_ms"], 2),
            )
        )
    return _markdown_table(headers, rows)


def strip_validation_tables(
    root: Path,
    language: str,
    run_dir: Path = STRIPS_RUN_DIR,
    split_dir: Path = DEFAULT_SPLIT_DIR,
) -> dict[str, str]:
    """Build bilingual strip-comparison tables from saved validation artifacts."""
    if language not in COLUMNS:
        raise ValueError(f"Unsupported language {language!r}; expected 'pt_br' or 'en_us'")
    loaded = load_strip_comparison_artifacts(root, run_dir=run_dir, split_dir=split_dir)
    return {"strip_comparison": _strip_comparison_table(language, loaded)}


def model_validation_tables(
    root: Path,
    language: str,
    run_dir: Path = BASELINE_RUN_DIR,
    split_dir: Path = DEFAULT_SPLIT_DIR,
) -> dict[str, str]:
    """Build bilingual Markdown tables from saved validation artifacts without retraining."""
    if language not in COLUMNS:
        raise ValueError(f"Unsupported language {language!r}; expected 'pt_br' or 'en_us'")

    labels = COLUMNS[language]
    loaded = load_validated_baseline_artifacts(root, run_dir=run_dir, split_dir=split_dir)
    params = loaded["parameters"]
    metrics = loaded["metrics"]
    confusion = metrics["confusion"]
    timings = metrics["timings_seconds"]
    rule = metrics["threshold_rule"]

    fit_c = metrics["counts"]["fit"]
    val_c = metrics["counts"]["validation"]
    geom = params["image_geometry"]
    lbp = params["lbp"]
    clf_params = params["estimator"]["classifier_params"]
    cfg_names = labels["config_rows"]

    configuration_rows = [
        (cfg_names["run_id"], f"`{metrics['run_id']}`"),
        (cfg_names["split_sha256"], f"`{metrics['split_sha256']}`"),
        (
            cfg_names["partitions"],
            labels["partitions_value"].format(
                fit_total=_format_int(fit_c["total"], language),
                fit_pos=fit_c["positives"],
                fit_neg=_format_int(fit_c["negatives"], language),
                val_total=_format_int(val_c["total"], language),
                val_pos=val_c["positives"],
                val_neg=_format_int(val_c["negatives"], language),
            ),
        ),
        (cfg_names["geometry"], labels["geometry_value"].format(w=geom["width"], h=geom["height"])),
        (
            cfg_names["lbp"],
            labels["lbp_value"].format(
                p=lbp["neighbors"], r=int(lbp["radius"]), bins=lbp["bins_per_region"]
            ),
        ),
        (
            cfg_names["padding"],
            labels["padding_value"].format(dim=params["descriptor_dim"]),
        ),
        (cfg_names["bands"], labels["bands_value"]),
        (
            cfg_names["estimator"],
            labels["estimator_value"].format(alpha=clf_params["alpha"]),
        ),
    ]

    resolution_str = f"{geom['width']} × {geom['height']}"
    threshold_str = (
        "zero_alerts"
        if rule["zero_alerts"]
        else _format_number(rule["threshold"], language, decimals=4)
    )
    validation_rows = [
        (
            labels["baseline_name"],
            resolution_str,
            _format_number(metrics["average_precision"], language, decimals=4),
            threshold_str,
            _format_number(confusion["recall"], language, decimals=4),
            _format_number(confusion["fpr"], language, decimals=4),
            str(confusion["tp"]),
            str(confusion["fp"]),
            str(confusion["tn"]),
            str(confusion["fn"]),
            str(confusion["alerts"]),
        )
    ]

    timing_names = labels["timing_rows"]
    timing_rows = [
        (
            timing_names[key],
            _format_number(timings[key], language, decimals=3),
        )
        for key in (
            "fit_extraction_seconds",
            "val_extraction_seconds",
            "total_extraction_seconds",
            "fit_model_seconds",
            "predict_val_seconds",
            "total_seconds",
        )
    ]

    c1_str = _format_int(metrics["area_cuts"]["c1"], language)
    c2_str = _format_int(metrics["area_cuts"]["c2"], language)
    band_rows = []
    for band in metrics["recall_by_area_band"]:
        band_label = labels["band_labels"][band["rule"]].format(c1=c1_str, c2=c2_str)
        band_rows.append(
            (
                band_label,
                str(band["support"]),
                str(band["hits"]),
                _format_number(band["recall"], language, decimals=4),
            )
        )

    comparison, checkpoints, cpu_cost = _comparison_tables(root, split_dir, language, run_dir, loaded)

    return {
        "configuration": _markdown_table(labels["configuration"], configuration_rows),
        "validation_metrics": _markdown_table(labels["validation_metrics"], validation_rows),
        "timings": _markdown_table(labels["timings"], timing_rows),
        "area_bands": _markdown_table(labels["area_bands"], band_rows),
        "model_comparison": comparison,
        "checkpoints": checkpoints,
        "cpu_cost": cpu_cost,
    }
