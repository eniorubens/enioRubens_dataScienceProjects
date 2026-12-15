"""Synthetic tests for official-training selection, stratified splitting, and area terciles."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from kolektorsdd2.splits import (
    SEED,
    create_development_split,
    load_split,
    load_split_manifests,
    save_split,
    split_from_manifest,
)


def _make_synthetic_manifest(n_neg: int = 40, n_pos: int = 12, n_test: int = 10) -> list[dict]:
    rows = []
    for i in range(n_neg):
        rows.append(
            {
                "image": f"train/{10000 + i}.png",
                "mask": f"train/{10000 + i}_GT.png",
                "split": "train",
                "label": 0,
                "mask_pixels": 0,
            }
        )
    for i in range(n_pos):
        rows.append(
            {
                "image": f"train/{11000 + i}.png",
                "mask": f"train/{11000 + i}_GT.png",
                "split": "train",
                "label": 1,
                "mask_pixels": (i + 1) * 100,
            }
        )
    for i in range(n_test):
        rows.append(
            {
                "image": f"test/{20000 + i}.png",
                "mask": f"test/{20000 + i}_GT.png",
                "split": "test",
                "label": int(i % 4 == 0),
                "mask_pixels": 500 if i % 4 == 0 else 0,
            }
        )
    return rows


def test_split_excludes_test_covers_train_once_and_stratifies() -> None:
    manifest = _make_synthetic_manifest(n_neg=40, n_pos=12, n_test=15)
    split, fit_rows, val_rows = create_development_split(manifest)

    expected_train_ids = {row["image"] for row in manifest if row["split"] == "train"}
    test_ids = {row["image"] for row in manifest if row["split"] == "test"}

    fit_set = set(split.fit_ids)
    val_set = set(split.val_ids)

    assert split.seed == SEED
    assert split.val_fraction == 0.25
    assert fit_set.isdisjoint(val_set)
    assert fit_set | val_set == expected_train_ids
    assert fit_set.isdisjoint(test_ids)
    assert val_set.isdisjoint(test_ids)

    assert len(split.fit_ids) == len(fit_set) == 39
    assert len(split.val_ids) == len(val_set) == 13
    assert list(split.fit_ids) == sorted(split.fit_ids)
    assert list(split.val_ids) == sorted(split.val_ids)

    assert split.counts["fit"] == {"total": 39, "negatives": 30, "positives": 9}
    assert split.counts["validation"] == {"total": 13, "negatives": 10, "positives": 3}
    assert len(fit_rows) == 39
    assert len(val_rows) == 13


def test_split_is_stable_under_row_permutation_and_mixed_train_test() -> None:
    base_manifest = _make_synthetic_manifest(n_neg=32, n_pos=16, n_test=12)
    base_split, _, _ = create_development_split(base_manifest)

    rng = random.Random(99)
    shuffled_manifest = list(base_manifest)
    rng.shuffle(shuffled_manifest)
    shuffled_split, _, _ = create_development_split(shuffled_manifest)

    assert shuffled_split.fit_ids == base_split.fit_ids
    assert shuffled_split.val_ids == base_split.val_ids
    assert shuffled_split.split_sha256 == base_split.split_sha256
    assert shuffled_split.counts == base_split.counts
    assert shuffled_split.area_terciles == base_split.area_terciles


def test_split_rejects_duplicate_training_ids() -> None:
    manifest = _make_synthetic_manifest(n_neg=12, n_pos=8, n_test=4)
    manifest.append(dict(manifest[0]))

    with pytest.raises(ValueError, match="Duplicate official training image IDs"):
        create_development_split(manifest)


def test_split_area_terciles_use_only_fit_positives() -> None:
    manifest = _make_synthetic_manifest(n_neg=20, n_pos=12, n_test=5)
    split, fit_rows, _ = create_development_split(manifest)

    fit_pos_areas = [row["mask_pixels"] for row in fit_rows if row["label"] == 1]
    expected_c1, expected_c2 = np.quantile(fit_pos_areas, [1 / 3, 2 / 3]).tolist()

    assert split.area_terciles["c1"] == pytest.approx(expected_c1)
    assert split.area_terciles["c2"] == pytest.approx(expected_c2)
    assert split.area_terciles["positive_count"] == len(fit_pos_areas)
    assert [band["rule"] for band in split.area_terciles["intervals"]] == [
        "<= c1",
        "> c1 e <= c2",
        "> c2",
    ]


def test_save_and_load_split_round_trip_and_hash_verification(tmp_path) -> None:
    manifest = _make_synthetic_manifest(n_neg=24, n_pos=8, n_test=6)
    manifest_path = tmp_path / "manifesto.csv"
    lines = ["image,mask,split,label,mask_pixels"]
    for row in manifest:
        lines.append(
            f"{row['image']},{row['mask']},{row['split']},{row['label']},{row['mask_pixels']}"
        )
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    split, fit_rows, val_rows = split_from_manifest(manifest_path)
    paths = save_split(split, fit_rows, val_rows, output_dir=tmp_path / "divisao")

    loaded_split = load_split(tmp_path / "divisao")
    assert loaded_split == split

    loaded_2, loaded_fit, loaded_val = load_split_manifests(tmp_path / "divisao")
    assert loaded_2 == split
    assert [row["image"] for row in loaded_fit] == list(split.fit_ids)
    assert [row["image"] for row in loaded_val] == list(split.val_ids)

    tampered = json.loads(paths["json"].read_text(encoding="utf-8"))
    tampered["fit_ids"][0], tampered["val_ids"][0] = tampered["val_ids"][0], tampered["fit_ids"][0]
    paths["json"].write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_split(paths["json"])


def test_load_rejects_modified_counts_terciles_and_test_rows(tmp_path) -> None:
    split, fit_rows, val_rows = create_development_split(_make_synthetic_manifest())
    paths = save_split(split, fit_rows, val_rows, output_dir=tmp_path)
    original = paths["json"].read_text(encoding="utf-8")

    payload = json.loads(original)
    payload["counts"]["fit"]["positives"] += 1
    paths["json"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="counts do not match"):
        load_split_manifests(tmp_path)

    payload = json.loads(original)
    payload["area_terciles"]["c1"] += 1
    paths["json"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="area terciles do not match"):
        load_split_manifests(tmp_path)

    paths["json"].write_text(original, encoding="utf-8")
    with paths["validation"].open("a", encoding="utf-8") as file:
        file.write("test/999.png,test/999_GT.png,test,0,0\n")
    with pytest.raises(ValueError, match="only official training rows"):
        load_split_manifests(tmp_path)


def test_split_rejects_invalid_manifest_inputs() -> None:
    with pytest.raises(ValueError, match="Unexpected split"):
        create_development_split(
            [
                {
                    "image": "train/1.png",
                    "split": "val",
                    "label": 0,
                    "mask_pixels": 0,
                }
            ]
        )

    with pytest.raises(ValueError, match="needs at least 2 rows"):
        create_development_split(
            [
                {"image": "train/1.png", "split": "train", "label": 0, "mask_pixels": 0},
                {"image": "train/2.png", "split": "train", "label": 0, "mask_pixels": 0},
                {"image": "train/3.png", "split": "train", "label": 1, "mask_pixels": 50},
            ]
        )
