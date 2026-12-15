"""Create and load the stratified development split from the official training manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import OUTPUT, write_csv, write_json

SEED = 20261214
VAL_FRACTION = 0.25
DEFAULT_MANIFEST = OUTPUT / "manifesto.csv"
DEFAULT_SPLIT_DIR = Path("outputs/divisao")
REQUIRED_MANIFEST_COLUMNS = ("image", "split", "label", "mask_pixels")


@dataclass(frozen=True)
class DevelopmentSplit:
    """Frozen stratified fit/validation split and fit-derived area tercile cuts."""

    seed: int
    val_fraction: float
    split_sha256: str
    fit_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    sizes: dict[str, int]
    counts: dict[str, dict[str, int]]
    area_terciles: dict[str, Any]
    manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the split metadata and ID lists into a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "seed": self.seed,
            "val_fraction": self.val_fraction,
            "split_sha256": self.split_sha256,
            "sizes": self.sizes,
            "counts": self.counts,
            "area_terciles": self.area_terciles,
            "fit_ids": list(self.fit_ids),
            "val_ids": list(self.val_ids),
        }
        if self.manifest_sha256 is not None:
            payload["manifest_sha256"] = self.manifest_sha256
        return payload


def _parse_int(value: Any, field: str, image_id: str) -> int:
    """Parse an integer field while rejecting booleans and malformed values."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"Invalid boolean for {field} on image {image_id!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip()
    if not text:
        raise ValueError(f"Missing {field} value on image {image_id!r}")
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {field} on image {image_id!r}: {value!r}") from exc
    return parsed


def read_manifest(path: Path | str) -> list[dict[str, str]]:
    """Read a manifest CSV and validate the required columns."""
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Empty manifest CSV: {manifest_path}")
        missing_cols = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Manifest missing required columns {missing_cols}: {manifest_path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest contains no rows: {manifest_path}")
    return rows


def select_official_train_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Select official training rows, reject duplicate train IDs, and sort by canonical ID."""
    train_rows: list[dict[str, Any]] = []
    seen_train_ids: set[str] = set()
    duplicate_ids: set[str] = set()

    for raw in rows:
        missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in raw]
        if missing:
            raise ValueError(f"Manifest row missing required columns {missing}")

        image_id = str(raw["image"]).strip()
        if not image_id:
            raise ValueError("Manifest row has empty image ID")

        split = str(raw["split"]).strip()
        if split not in {"train", "test"}:
            raise ValueError(f"Unexpected split {split!r} for image {image_id!r}")
        if split != "train":
            continue

        if image_id in seen_train_ids:
            duplicate_ids.add(image_id)
            continue
        seen_train_ids.add(image_id)

        label = _parse_int(raw["label"], "label", image_id)
        if label not in {0, 1}:
            raise ValueError(f"Invalid label {label!r} for image {image_id!r}; expected 0 or 1")

        mask_pixels = _parse_int(raw["mask_pixels"], "mask_pixels", image_id)
        if mask_pixels < 0:
            raise ValueError(f"Negative mask_pixels {mask_pixels} for image {image_id!r}")

        normalized = dict(raw)
        normalized["image"] = image_id
        normalized["split"] = split
        normalized["label"] = label
        normalized["mask_pixels"] = mask_pixels
        train_rows.append(normalized)

    if duplicate_ids:
        ordered_dups = sorted(duplicate_ids)
        raise ValueError(f"Duplicate official training image IDs: {ordered_dups}")
    if not train_rows:
        raise ValueError("No official training rows found in manifest")

    return sorted(train_rows, key=lambda row: row["image"])


def compute_area_terciles(fit_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute positive-defect area terciles from fit rows using <= c1, (c1, c2], > c2."""
    areas = [int(row["mask_pixels"]) for row in fit_rows if int(row["label"]) == 1]
    if not areas:
        raise ValueError("Cannot compute area terciles without positive rows in fit subset")

    c1, c2 = (float(value) for value in np.quantile(np.asarray(areas, dtype=np.float64), [1 / 3, 2 / 3]))
    return {
        "c1": c1,
        "c2": c2,
        "positive_count": len(areas),
        "min_area": min(areas),
        "max_area": max(areas),
        "intervals": [
            {"band": "tercil_1", "rule": "<= c1", "min_exclusive": None, "max_inclusive": c1},
            {"band": "tercil_2", "rule": "> c1 e <= c2", "min_exclusive": c1, "max_inclusive": c2},
            {"band": "tercil_3", "rule": "> c2", "min_exclusive": c2, "max_inclusive": None},
        ],
    }


def compute_split_hash(
    seed: int,
    val_fraction: float,
    fit_ids: Sequence[str],
    val_ids: Sequence[str],
) -> str:
    """Compute a deterministic SHA-256 digest identifying the development split."""
    canonical = {
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "fit_ids": list(fit_ids),
        "val_ids": list(val_ids),
    }
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _count_classes(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Summarize total, negative, and positive row counts."""
    positives = sum(1 for row in rows if int(row["label"]) == 1)
    negatives = len(rows) - positives
    return {"total": len(rows), "negatives": negatives, "positives": positives}


def create_development_split(
    rows: Iterable[Mapping[str, Any]],
    *,
    seed: int = SEED,
    val_fraction: float = VAL_FRACTION,
    manifest_sha256: str | None = None,
) -> tuple[DevelopmentSplit, list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a stratified 75/25 fit/validation split exclusively from official training rows."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction!r}")

    train_rows = select_official_train_rows(rows)
    by_label = {
        0: [row for row in train_rows if row["label"] == 0],
        1: [row for row in train_rows if row["label"] == 1],
    }
    for label, group in by_label.items():
        if len(group) < 2:
            raise ValueError(
                f"Official training class {label} needs at least 2 rows to split, found {len(group)}"
            )

    rng = np.random.default_rng(seed)
    fit_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for label in (0, 1):
        group = by_label[label]
        n_total = len(group)
        n_val = max(1, min(n_total - 1, round(n_total * val_fraction)))
        permuted = rng.permutation(n_total)
        val_indices = set(permuted[:n_val].tolist())
        for idx, row in enumerate(group):
            if idx in val_indices:
                val_rows.append(row)
            else:
                fit_rows.append(row)

    fit_rows.sort(key=lambda row: row["image"])
    val_rows.sort(key=lambda row: row["image"])

    fit_ids = tuple(row["image"] for row in fit_rows)
    val_ids = tuple(row["image"] for row in val_rows)

    if len(set(fit_ids) & set(val_ids)) > 0:
        raise AssertionError("Fit and validation sets must be disjoint")
    if len(fit_ids) + len(val_ids) != len(train_rows):
        raise AssertionError("Split sizes must sum to official training total")

    area_terciles = compute_area_terciles(fit_rows)
    split_sha256 = compute_split_hash(seed, val_fraction, fit_ids, val_ids)

    split = DevelopmentSplit(
        seed=int(seed),
        val_fraction=float(val_fraction),
        split_sha256=split_sha256,
        fit_ids=fit_ids,
        val_ids=val_ids,
        sizes={
            "official_train": len(train_rows),
            "fit": len(fit_rows),
            "validation": len(val_rows),
        },
        counts={
            "official_train": _count_classes(train_rows),
            "fit": _count_classes(fit_rows),
            "validation": _count_classes(val_rows),
        },
        area_terciles=area_terciles,
        manifest_sha256=manifest_sha256,
    )
    return split, fit_rows, val_rows


def split_from_manifest(
    manifest_path: Path | str = DEFAULT_MANIFEST,
    *,
    seed: int = SEED,
    val_fraction: float = VAL_FRACTION,
) -> tuple[DevelopmentSplit, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load a manifest CSV file and build the stratified development split."""
    path = Path(manifest_path)
    with path.open("rb") as file:
        manifest_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    rows = read_manifest(path)
    return create_development_split(
        rows, seed=seed, val_fraction=val_fraction, manifest_sha256=manifest_sha256
    )


def save_split(
    split: DevelopmentSplit,
    fit_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    output_dir: Path | str = DEFAULT_SPLIT_DIR,
) -> dict[str, Path]:
    """Persist split metadata JSON and fit/validation manifest CSVs."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "divisao.json"
    fit_path = target / "ajuste.csv"
    val_path = target / "validacao.csv"

    write_json(json_path, split.to_dict())
    fit_fields = list(fit_rows[0].keys()) if fit_rows else list(REQUIRED_MANIFEST_COLUMNS)
    val_fields = list(val_rows[0].keys()) if val_rows else list(REQUIRED_MANIFEST_COLUMNS)
    write_csv(fit_path, [dict(row) for row in fit_rows], fields=fit_fields)
    write_csv(val_path, [dict(row) for row in val_rows], fields=val_fields)
    return {"json": json_path, "fit": fit_path, "validation": val_path}


def load_split(path: Path | str = DEFAULT_SPLIT_DIR) -> DevelopmentSplit:
    """Load a saved development split JSON (or directory) and verify its SHA-256."""
    source = Path(path)
    json_path = source / "divisao.json" if source.is_dir() else source
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    fit_ids = tuple(payload["fit_ids"])
    val_ids = tuple(payload["val_ids"])
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError("Duplicate IDs found in fit_ids")
    if len(set(val_ids)) != len(val_ids):
        raise ValueError("Duplicate IDs found in val_ids")
    if set(fit_ids) & set(val_ids):
        raise ValueError("Overlap found between fit_ids and val_ids")

    expected_hash = compute_split_hash(
        payload["seed"], payload["val_fraction"], fit_ids, val_ids
    )
    if payload["split_sha256"] != expected_hash:
        raise ValueError(
            f"Split SHA-256 mismatch: expected {expected_hash}, got {payload['split_sha256']}"
        )

    return DevelopmentSplit(
        seed=int(payload["seed"]),
        val_fraction=float(payload["val_fraction"]),
        split_sha256=payload["split_sha256"],
        fit_ids=fit_ids,
        val_ids=val_ids,
        sizes=payload["sizes"],
        counts=payload["counts"],
        area_terciles=payload["area_terciles"],
        manifest_sha256=payload.get("manifest_sha256"),
    )


def load_split_manifests(
    split_dir: Path | str = DEFAULT_SPLIT_DIR,
) -> tuple[DevelopmentSplit, list[dict[str, Any]], list[dict[str, Any]]]:
    """Load the verified split metadata together with its fit and validation manifests."""
    directory = Path(split_dir)
    split = load_split(directory)
    fit_manifest = read_manifest(directory / "ajuste.csv")
    val_manifest = read_manifest(directory / "validacao.csv")
    if any(row["split"] != "train" for row in (*fit_manifest, *val_manifest)):
        raise ValueError("Development manifests must contain only official training rows")
    fit_rows = select_official_train_rows(fit_manifest)
    val_rows = select_official_train_rows(val_manifest)

    if tuple(row["image"] for row in fit_rows) != split.fit_ids:
        raise ValueError("Fit manifest IDs do not match divisao.json fit_ids")
    if tuple(row["image"] for row in val_rows) != split.val_ids:
        raise ValueError("Validation manifest IDs do not match divisao.json val_ids")

    counts = {
        "official_train": _count_classes([*fit_rows, *val_rows]),
        "fit": _count_classes(fit_rows),
        "validation": _count_classes(val_rows),
    }
    sizes = {key: count["total"] for key, count in counts.items()}
    if counts != split.counts or sizes != split.sizes:
        raise ValueError("Development manifest counts do not match divisao.json")
    if compute_area_terciles(fit_rows) != split.area_terciles:
        raise ValueError("Fit manifest area terciles do not match divisao.json")

    return split, fit_rows, val_rows


def main() -> None:
    """Generate and persist the development split from the official manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    args = parser.parse_args()

    split, fit_rows, val_rows = split_from_manifest(
        args.manifest, seed=args.seed, val_fraction=args.val_fraction
    )
    paths = save_split(split, fit_rows, val_rows, output_dir=args.output)
    print(
        f"Saved split {split.split_sha256} | "
        f"fit={split.sizes['fit']} ({split.counts['fit']['positives']}+/"
        f"{split.counts['fit']['negatives']}-) | "
        f"validation={split.sizes['validation']} ({split.counts['validation']['positives']}+/"
        f"{split.counts['validation']['negatives']}-) | "
        f"output={paths['json']}"
    )


if __name__ == "__main__":
    main()
