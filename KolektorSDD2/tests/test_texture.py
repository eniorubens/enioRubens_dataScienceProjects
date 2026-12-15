"""Synthetic tests for the uniform LBP texture baseline and artifact pipeline."""

from __future__ import annotations

import json
from zipfile import ZipFile

import joblib
import numpy as np
import pytest
from PIL import Image

from kolektorsdd2.evaluation import load_threshold_rule, read_scores
from kolektorsdd2.splits import save_split, split_from_manifest
from kolektorsdd2.texture import (
    DESCRIPTOR_DIM,
    IMAGE_SIZE,
    LBP_BINS,
    compute_uniform_lbp_map,
    extract_descriptor_from_image,
    extract_features_from_archive,
    extract_lbp_descriptor,
    fit_and_score,
    height_band_slices,
    letterbox_content_box,
    preprocess_for_texture,
    run_texture_baseline,
    valid_lbp_mask,
)


def _synthetic_image(rng: np.random.Generator, *, positive: bool, size: tuple[int, int] = (160, 448)) -> Image.Image:
    """Create a synthetic RGB image where positives carry a textured patch."""
    width, height = size
    # Smooth intensity background with slight random offset per image.
    offset = int(rng.integers(0, 15))
    grad = np.linspace(100 + offset, 140 + offset, height, dtype=np.float64)[:, None]
    base = np.broadcast_to(grad, (height, width)).astype(np.uint8).copy()
    if positive:
        # High-contrast 4-px stripe patch surviving bilinear resizing cleanly.
        y0, y1 = height // 2 - 60, height // 2 + 60
        x0, x1 = width // 2 - 40, width // 2 + 40
        stripes = ((np.indices((y1 - y0, x1 - x0)).sum(axis=0) // 4) % 2) * 180 + 20
        base[y0:y1, x0:x1] = stripes.astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def test_uniform_lbp_map_and_height_bands_geometry() -> None:
    zeros = np.zeros((448, 160), dtype=np.uint8)
    lbp_zeros = compute_uniform_lbp_map(zeros)
    assert lbp_zeros.shape == (448, 160)
    assert np.all(lbp_zeros == 8)

    slices = height_band_slices(448, 3)
    assert slices == [(0, 150), (150, 299), (299, 448)]
    assert slices[0][0] == 0
    assert slices[0][1] == slices[1][0]
    assert slices[1][1] == slices[2][0]
    assert slices[2][1] == 448


def test_descriptor_dimension_stability_and_band_locality() -> None:
    rng = np.random.default_rng(123)
    for raw_size in ((230, 636), (184, 627), (160, 448)):
        img = _synthetic_image(rng, positive=True, size=raw_size)
        gray = preprocess_for_texture(img, size=IMAGE_SIZE)
        assert gray.shape == (448, 160)

        desc = extract_descriptor_from_image(img, size=IMAGE_SIZE)
        assert desc.shape == (DESCRIPTOR_DIM,)
        assert np.isfinite(desc).all()
        for region_idx in range(4):
            sub_hist = desc[region_idx * LBP_BINS : (region_idx + 1) * LBP_BINS]
            assert sub_hist.sum() == pytest.approx(1.0)
            assert np.all(sub_hist >= 0.0)

    # Putting texture only in the top band must affect faixa_1 without changing faixa_3.
    clean = np.full((448, 160), 100, dtype=np.uint8)
    top_defect = clean.copy()
    top_defect[20:80, 30:130] = ((np.indices((60, 100)).sum(axis=0) % 2) * 200).astype(np.uint8)

    desc_clean = extract_descriptor_from_image(Image.fromarray(clean, mode="L"))
    desc_top = extract_descriptor_from_image(Image.fromarray(top_defect, mode="L"))

    assert not np.allclose(desc_clean[10:20], desc_top[10:20])
    assert np.allclose(desc_clean[30:40], desc_top[30:40])


def test_letterbox_padding_and_border_rim_are_excluded_while_real_dark_pixels_remain_eligible() -> None:
    source_size = (184, 627)
    left, top, content_w, content_h = letterbox_content_box(source_size, IMAGE_SIZE)
    assert left > 0
    mask = valid_lbp_mask(source_size, IMAGE_SIZE)

    assert not mask[:, : left + 1].any()
    assert not mask[:, left + content_w - 1 :].any()
    assert mask[top + 1 : top + content_h - 1, left + 1 : left + content_w - 1].all()

    rng = np.random.default_rng(7)
    base = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0]), 0, dtype=np.uint8)
    interior = rng.integers(0, 256, size=(content_h, content_w), dtype=np.uint8)
    # Include real zero-valued dark pixels inside the valid interior.
    interior[40:70, 30:60] = 0
    base[top : top + content_h, left : left + content_w] = interior

    noisy_padding = base.copy()
    outside = np.ones_like(mask, dtype=bool)
    outside[top : top + content_h, left : left + content_w] = False
    noisy_padding[outside] = rng.integers(1, 256, size=int(outside.sum()), dtype=np.uint8)

    desc_zero_pad = extract_lbp_descriptor(base, valid_mask=mask)
    desc_noisy_pad = extract_lbp_descriptor(noisy_padding, valid_mask=mask)
    assert np.array_equal(desc_zero_pad, desc_noisy_pad)

    # Modifying real dark pixels inside the valid interior must alter the descriptor.
    brightened = base.copy()
    brightened[top + 40 : top + 70, left + 30 : left + 60] = 180
    desc_brightened = extract_lbp_descriptor(brightened, valid_mask=mask)
    assert not np.allclose(desc_zero_pad, desc_brightened)

    # Constant images with different aspect ratios (different letterbox padding) must match.
    const_narrow = Image.new("RGB", (184, 627), color=(128, 128, 128))
    const_wide = Image.new("RGB", (241, 597), color=(128, 128, 128))
    desc_narrow = extract_descriptor_from_image(const_narrow, size=IMAGE_SIZE)
    desc_wide = extract_descriptor_from_image(const_wide, size=IMAGE_SIZE)
    assert np.allclose(desc_narrow, desc_wide)
    expected_const = np.tile(np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.float64), 4)
    assert np.allclose(desc_narrow, expected_const)


def test_fit_and_score_validates_descriptor_dim_and_id_order() -> None:
    X_fit = np.zeros((4, DESCRIPTOR_DIM), dtype=np.float64)
    y_fit = np.array([0, 0, 1, 1], dtype=np.int64)
    X_val = np.zeros((2, DESCRIPTOR_DIM), dtype=np.float64)

    with pytest.raises(ValueError, match="Expected 40 features"):
        fit_and_score(X_fit[:, :10], y_fit, X_val, ["train/1.png", "train/2.png"])

    with pytest.raises(ValueError, match="Fit ID order mismatch"):
        fit_and_score(
            X_fit,
            y_fit,
            X_val,
            ["train/1.png", "train/2.png"],
            fit_ids=["b", "a", "c", "d"],
            expected_fit_ids=["a", "b", "c", "d"],
        )

    with pytest.raises(ValueError, match="Validation ID order mismatch"):
        fit_and_score(
            X_fit,
            y_fit,
            X_val,
            ["train/2.png", "train/1.png"],
            expected_val_ids=["train/1.png", "train/2.png"],
        )

    with pytest.raises(ValueError, match="both classes"):
        fit_and_score(X_fit, np.zeros(4, dtype=np.int64), X_val, ["train/1.png", "train/2.png"])


def test_end_to_end_texture_baseline_on_synthetic_zip(tmp_path) -> None:
    rng = np.random.default_rng(20261214)
    zip_path = tmp_path / "synthetic.zip"
    manifest_rows = []

    with ZipFile(zip_path, "w") as archive:
        for idx in range(24):
            member = f"train/{10000 + idx}.png"
            mask_member = f"train/{10000 + idx}_GT.png"
            image = _synthetic_image(rng, positive=False)
            with archive.open(member, "w") as dest:
                image.save(dest, format="PNG")
            manifest_rows.append(
                {
                    "image": member,
                    "mask": mask_member,
                    "split": "train",
                    "label": 0,
                    "mask_pixels": 0,
                }
            )
        for idx in range(12):
            member = f"train/{11000 + idx}.png"
            mask_member = f"train/{11000 + idx}_GT.png"
            image = _synthetic_image(rng, positive=True)
            with archive.open(member, "w") as dest:
                image.save(dest, format="PNG")
            manifest_rows.append(
                {
                    "image": member,
                    "mask": mask_member,
                    "split": "train",
                    "label": 1,
                    "mask_pixels": (idx + 1) * 150,
                }
            )
        # Official test rows exist in the manifest but are NOT added to the ZIP;
        # any accidental read of test rows would raise KeyError.
        for idx in range(6):
            manifest_rows.append(
                {
                    "image": f"test/{20000 + idx}.png",
                    "mask": f"test/{20000 + idx}_GT.png",
                    "split": "test",
                    "label": int(idx % 2 == 0),
                    "mask_pixels": 300 if idx % 2 == 0 else 0,
                }
            )

    manifest_path = tmp_path / "manifesto.csv"
    csv_lines = ["image,mask,split,label,mask_pixels"]
    for row in manifest_rows:
        csv_lines.append(
            f"{row['image']},{row['mask']},{row['split']},{row['label']},{row['mask_pixels']}"
        )
    manifest_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    split, fit_rows, val_rows = split_from_manifest(manifest_path)
    split_dir = tmp_path / "divisao"
    save_split(split, fit_rows, val_rows, output_dir=split_dir)

    result = run_texture_baseline(
        archive_path=zip_path,
        split_dir=split_dir,
        output_root=tmp_path / "experimentos",
        run_id="synthetic_run",
    )

    artifacts = result["artifacts"]
    metrics = json.loads((tmp_path / "experimentos" / "synthetic_run" / "metricas.json").read_text("utf-8"))
    params = json.loads((tmp_path / "experimentos" / "synthetic_run" / "parametros.json").read_text("utf-8"))

    assert metrics["run_id"] == "synthetic_run"
    assert metrics["split_sha256"] == split.split_sha256
    assert metrics["descriptor_dim"] == DESCRIPTOR_DIM
    assert metrics["fit_id_order_verified"] is True
    assert metrics["val_id_order_verified"] is True
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["timings_seconds"]["total_extraction_seconds"] > 0.0
    assert metrics["timings_seconds"]["fit_model_seconds"] >= 0.0

    assert params["split_sha256"] == split.split_sha256
    assert params["image_geometry"]["width"] == 160
    assert params["image_geometry"]["height"] == 448

    saved_scores = read_scores(artifacts["validation_scores"])
    assert [row["image"] for row in saved_scores] == list(split.val_ids)
    assert all(0.0 <= row["score"] <= 1.0 for row in saved_scores)

    loaded_rule = load_threshold_rule(artifacts["threshold_rule"])
    assert loaded_rule == metrics["threshold_rule"]

    estimator = joblib.load(artifacts["estimator"])
    X_val, _, _, _ = extract_features_from_archive(zip_path, val_rows)
    pos_idx = list(estimator.named_steps["classifier"].classes_).index(1)
    reloaded_scores = estimator.predict_proba(X_val)[:, pos_idx]
    assert np.allclose(reloaded_scores, [row["score"] for row in saved_scores])
