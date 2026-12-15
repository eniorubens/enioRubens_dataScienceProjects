"""Build the bilingual tables for the data and protocol notebooks."""

import csv
import json
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from .data import OUTPUT, SIZES
from .evaluation import DEFAULT_MAX_FPR
from .splits import DEFAULT_SPLIT_DIR, load_split_manifests

COLUMNS = {
    "pt_br": {
        "inventory": (
            "Partição oficial",
            "Imagens",
            "Positivas",
            "Negativas",
            "% positivas",
        ),
        "retention": (
            "Resolução",
            "Máscaras zeradas",
            "Com 1 a 4 px",
            "Mínimo (px)",
            "Mediana (px)",
        ),
        "example": (
            "Menor defeito",
            "Original (px)",
            "96 × 256 (px)",
            "160 × 448 (px)",
        ),
        "pilot": (
            "Resolução",
            "Repetição",
            "Aquecimento (s)",
            "Após aquecimento (s/época)",
            "RAM (MiB)",
        ),
        "split": (
            "Partição",
            "Imagens",
            "Positivas",
            "Negativas",
            "Faixa 1",
            "Faixa 2",
            "Faixa 3",
        ),
        "operating_point": (
            "Teto de falsos alarmes",
            "Negativos na validação",
            "Máximo de falsos alarmes",
        ),
        "integrity": ("Verificação", "Resultado"),
        "train": "Treino",
        "test": "Teste",
        "fit": "Ajuste",
        "validation": "Validação",
        "original": "Original",
        "archive_sha256": "SHA-256 do ZIP",
        "missing_masks": "Imagens sem máscara",
        "orphan_masks": "Máscaras sem imagem",
        "errors": "Erros de leitura ou de integridade dos pares",
        "exact_duplicate_groups": "Grupos canônicos com duplicatas exatas",
    },
    "en_us": {
        "inventory": (
            "Official split",
            "Images",
            "Positives",
            "Negatives",
            "% positive",
        ),
        "retention": (
            "Resolution",
            "Empty masks",
            "With 1 to 4 px",
            "Minimum (px)",
            "Median (px)",
        ),
        "example": (
            "Smallest defect",
            "Original (px)",
            "96 × 256 (px)",
            "160 × 448 (px)",
        ),
        "pilot": (
            "Resolution",
            "Repeat",
            "Warm-up (s)",
            "After warm-up (s/epoch)",
            "RAM (MiB)",
        ),
        "split": (
            "Partition",
            "Images",
            "Positives",
            "Negatives",
            "Band 1",
            "Band 2",
            "Band 3",
        ),
        "operating_point": (
            "False alarm rate ceiling",
            "Validation negatives",
            "Maximum false alarms",
        ),
        "integrity": ("Check", "Result"),
        "train": "Training",
        "test": "Test",
        "fit": "Fit",
        "validation": "Validation",
        "original": "Original",
        "archive_sha256": "ZIP SHA-256",
        "missing_masks": "Images missing masks",
        "orphan_masks": "Masks missing images",
        "errors": "Read or pair integrity errors",
        "exact_duplicate_groups": "Canonical groups with exact duplicates",
    },
}


def find_project_root(start: Path | None = None) -> Path:
    """Locate the source checkout from the root or a notebook directory."""
    location = (start or Path.cwd()).resolve()
    for candidate in (location, *location.parents):
        if (candidate / "src/kolektorsdd2").is_dir() and (
            candidate / "pyproject.toml"
        ).is_file():
            return candidate
    raise FileNotFoundError(f"Could not find the KolektorSDD2 project above {location}")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _table(headers, rows, language):
    def line(values):
        cells = [
            f"{value:.2f}".replace(".", "," if language == "pt_br" else ".")
            if isinstance(value, float)
            else str(value)
            for value in values
        ]
        return "| " + " | ".join(cells) + " |"

    return "\n".join(
        (line(headers), line(["---"] * len(headers)), *(line(row) for row in rows))
    )


def data_protocol_tables(root: Path, language: str) -> dict[str, str]:
    """Load the reviewed artifacts and return equivalent Markdown tables in either language."""
    columns = COLUMNS[language]
    audit = _read_json(root / OUTPUT / "auditoria.json")
    retention = _read_csv(root / OUTPUT / "retencao_treino.csv")
    development, fit, validation = load_split_manifests(root / DEFAULT_SPLIT_DIR)

    inventory = []
    for part in ("train", "test"):
        positive = audit["split_label_counts"][f"{part}/1"]
        negative = audit["split_label_counts"][f"{part}/0"]
        total = positive + negative
        inventory.append(
            (columns[part], total, positive, negative, 100 * positive / total)
        )
    integrity = [(columns["archive_sha256"], f"`{audit['archive_sha256']}`")]
    for key in ("missing_masks", "orphan_masks", "errors", "exact_duplicate_groups"):
        integrity.append((columns[key], len(audit[key])))

    resolutions = [(f"{w} × {h}", f"mask_{w}x{h}") for w, h in SIZES]
    retention_rows = []
    for size, key in ((columns["original"], "original"), *resolutions):
        areas = [int(row[key]) for row in retention]
        retention_rows.append(
            (
                size,
                areas.count(0),
                sum(1 <= area <= 4 for area in areas),
                min(areas),
                median(areas),
            )
        )
    example = min(retention, key=lambda row: (int(row["original"]), row["image"]))
    example_rows = [
        (
            f"`{example['image']}`",
            example["original"],
            *(example[key] for _, key in resolutions),
        )
    ]

    pilot = []
    for width, height in SIZES:
        for repeat in (1, 2):
            run = _read_json(
                root / OUTPUT / f"piloto_{width}x{height}_cpu_{repeat}.json"
            )
            pilot.append(
                (
                    f"{width} × {height}",
                    repeat,
                    run["epoch_seconds"][0],
                    run["median_post_warmup_seconds"],
                    round(run["process_peak_ram_mib"]),
                )
            )

    cuts = tuple(development.area_terciles[key] for key in ("c1", "c2"))
    partitions = []
    for part, rows in (("fit", fit), ("validation", validation)):
        counts = development.counts[part]
        bands = Counter(
            bisect_left(cuts, row["mask_pixels"]) for row in rows if row["label"] == 1
        )
        partitions.append(
            (
                columns[part],
                counts["total"],
                counts["positives"],
                counts["negatives"],
                *(bands[i] for i in range(3)),
            )
        )
    negatives = development.counts["validation"]["negatives"]
    operating_point = [
        (
            100 * DEFAULT_MAX_FPR,
            negatives,
            int(Fraction(str(DEFAULT_MAX_FPR)) * negatives),
        )
    ]

    tables = {
        "inventory": inventory,
        "integrity": integrity,
        "retention": retention_rows,
        "example": example_rows,
        "pilot": pilot,
        "split": partitions,
        "operating_point": operating_point,
    }
    return {
        name: _table(columns[name], rows, language) for name, rows in tables.items()
    }
