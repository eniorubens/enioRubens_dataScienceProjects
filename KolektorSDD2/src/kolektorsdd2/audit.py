"""Audit the official archive and quantify mask retention in training images."""

import argparse
import hashlib
import math
import pickletools
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .data import ARCHIVE, OUTPUT, SIZES, letterbox, read_image, write_csv, write_json


def hash_pixels(image):
    """Hash decoded pixels together with shape and mode."""
    digest = hashlib.sha256(f"{image.mode}:{image.size}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def weak_split_inventory(archive, members, records):
    """Read only integer IDs and booleans from the weak-supervision metadata."""
    expected = {
        split: {int(Path(row["image"]).stem) for row in records if row["split"] == split}
        for split in ("train", "test")
    }
    inventory = []
    for member in members:
        if not member.startswith("split_weakly_") or not member.endswith(".pyb"):
            continue
        groups = []
        for operation, argument, _ in pickletools.genops(archive.read(member)):
            if operation.name == "EMPTY_LIST":
                groups.append([])
            elif operation.name == "BININT2":
                groups[-1].append([argument, None])
            elif operation.name in {"NEWTRUE", "NEWFALSE"}:
                groups[-1][-1][1] = operation.name == "NEWTRUE"
            elif operation.name not in {"PROTO", "FRAME", "MEMOIZE", "MARK",
                                        "TUPLE2", "APPENDS", "STOP"}:
                raise ValueError(f"Unexpected metadata operation: {operation.name}")
        root, train, test = groups
        if root or any(flag is None for group in (train, test) for _, flag in group):
            raise ValueError(f"Unexpected weak split structure: {member}")
        entry = {"member": member}
        for split, group in (("train", train), ("test", test)):
            ids = {identifier for identifier, _ in group}
            entry[split] = {
                "rows": len(group), "unique_ids": len(ids),
                "matches_manifest": ids == expected[split],
                "true_flags": sum(flag for _, flag in group),
            }
        inventory.append(entry)
    return inventory


def near_pairs(rows, thumbnails, left_split, right_split):
    """Rank non-exact pairs by grayscale thumbnail RMSE at 32 × 88."""
    left = np.array([i for i, row in enumerate(rows) if row["split"] == left_split])
    right = np.array([i for i, row in enumerate(rows) if row["split"] == right_split])
    matrix = np.stack(thumbnails).astype(np.float64)
    norms = np.einsum("ij,ij->i", matrix, matrix)
    squared = norms[left, None] + norms[None, right]
    squared -= 2 * (matrix[left] @ matrix[right].T)
    np.maximum(squared, 0, out=squared)
    if left_split == right_split:
        squared[np.tril_indices(len(left))] = np.inf
    hashes = np.array([row["pixels_sha256"] for row in rows])
    squared[hashes[left, None] == hashes[None, right]] = np.inf
    distances = np.sqrt(squared / matrix.shape[1])
    count = min(20, distances.size)
    best = np.argpartition(distances.ravel(), count - 1)[:count]
    pairs = []
    for index in sorted(best, key=lambda i: distances.flat[i]):
        i, j = np.unravel_index(index, distances.shape)
        if math.isfinite(distances[i, j]):
            pairs.append({
                "comparison": f"{left_split}/{right_split}",
                "image_a": rows[left[i]]["image"],
                "image_b": rows[right[j]]["image"],
                "rmse_0_255": round(float(distances[i, j]), 5),
            })
    counts = {str(limit): int(np.count_nonzero(distances <= limit)) for limit in (1, 2, 5)}
    return counts, pairs


def gallery(archive, positives, destination):
    """Show full frames and 3× nearest-neighbor details from training positives."""
    ordered = sorted(positives, key=lambda row: row["mask_pixels"])
    lost = [row for row in ordered if any(row[f"mask_{w}x{h}"] == 0 for w, h in SIZES)]
    examples = list({row["image"]: row for row in (
        *lost[:2], ordered[0], ordered[len(ordered) // 2], ordered[-1]
    )}.values())
    width, row_height = 260, 305
    sheet = Image.new("RGB", (width * 3, row_height * len(examples) + 45), "#141b23")
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(("Original", *(f"{w} x {h}" for w, h in SIZES))):
        draw.text((col * width + 12, 12), title, fill="white", font_size=19)
    for i, row in enumerate(examples):
        image, _ = read_image(archive, row["image"])
        mask, _ = read_image(archive, row["mask"])
        mask = mask.convert("L")
        x0, y0, x1, y1 = mask.getbbox()
        center = ((x0 + x1) / 2 / image.width, (y0 + y1) / 2 / image.height)
        for col, size in enumerate((image.size, *SIZES)):
            frame = letterbox(image.convert("RGB"), size, Image.Resampling.BILINEAR)
            label = letterbox(mask, size, Image.Resampling.NEAREST)
            rendered = Image.composite(Image.new("RGB", size, "#ff5247"), frame, label)
            scale = min(size[0] / image.width, size[1] / image.height)
            content = (round(image.width * scale), round(image.height * scale))
            cx, cy = [
                round(fraction * adjusted) + (canvas - adjusted) // 2
                for fraction, adjusted, canvas in zip(center, content, size)
            ]
            detail = rendered.crop((cx - 23, cy - 25, cx + 23, cy + 25))
            detail = detail.resize((138, 150), Image.Resampling.NEAREST)
            rendered.thumbnail((82, 224), Image.Resampling.LANCZOS)
            x, y = col * width + 12, i * row_height + 45
            sheet.paste(rendered, (x, y + 33))
            sheet.paste(detail, (x + 92, y + 65))
            count = np.count_nonzero(np.asarray(label))
            draw.text((x, y), f"{Path(row['image']).name}   |   {count} px", fill="white")
            draw.text((x + 92, y + 220), "Detalhe 3x", fill="#d0dde9")
    sheet.save(destination)


def main():
    """Run the integrity audit without extracting or mutating the archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    records, thumbnails, errors, unlisted, copies = [], [], [], [], []
    with ZipFile(args.archive) as archive:
        entries = [item for item in archive.infolist() if not item.is_dir()]
        names = {item.filename for item in entries}
        if len(names) != len(entries):
            raise ValueError("Duplicated ZIP member paths")
        images, masks = {}, {}
        for name in sorted(names):
            path = PurePosixPath(name)
            if path.parent.name in {"train", "test"} and path.suffix.lower() == ".png":
                if path.stem.endswith(" (copy)"):
                    original = path.with_name(path.stem.removesuffix(" (copy)") + ".png")
                    original = original.as_posix()
                    if original in names and archive.read(name) == archive.read(original):
                        copies.append({"copy": name, "original": original})
                        continue
                if path.stem.endswith("_GT"):
                    masks[path.with_name(path.stem[:-3] + ".png").as_posix()] = name
                else:
                    images[name] = path.parent.name
            else:
                unlisted.append(name)
        for name in sorted(images.keys() & masks.keys()):
            try:
                image, image_format = read_image(archive, name)
                mask, mask_format = read_image(archive, masks[name])
                if image.size != mask.size:
                    raise ValueError(f"Size mismatch: {image.size} vs {mask.size}")
                mask_array = np.asarray(mask)
                values = np.unique(mask_array).tolist()
                if mask_array.ndim != 2:
                    raise ValueError(f"Unexpected mask shape: {mask_array.shape}")
                area = int(np.count_nonzero(mask_array))
                records.append({
                    "image": name, "mask": masks[name], "split": images[name],
                    "width": image.width, "height": image.height,
                    "image_format": image_format, "mask_format": mask_format,
                    "image_mode": image.mode, "mask_mode": mask.mode,
                    "mask_values": "|".join(map(str, values)), "mask_pixels": area,
                    "label": int(area > 0), "pixels_sha256": hash_pixels(image),
                })
                thumbnail = image.convert("L").resize((32, 88), Image.Resampling.BOX)
                thumbnails.append(np.asarray(thumbnail).ravel())
                if images[name] == "train" and area:
                    for w, h in SIZES:
                        resized = letterbox(mask, (w, h), Image.Resampling.NEAREST)
                        records[-1][f"mask_{w}x{h}"] = int(np.count_nonzero(resized))
            except (BadZipFile, OSError, ValueError) as error:
                errors.append({"image": name, "error": str(error)})
        positives = [row for row in records if row["split"] == "train" and row["label"]]
        retention = [{"image": row["image"], "original": row["mask_pixels"], **{
            f"mask_{w}x{h}": row[f"mask_{w}x{h}"] for w, h in SIZES
        }} for row in positives]
        gallery(archive, positives, args.output / "galeria.png")
        weak_splits = weak_split_inventory(archive, unlisted, records)
    keys = [key for key in records[0] if key not in {f"mask_{w}x{h}" for w, h in SIZES}]
    write_csv(args.output / "manifesto.csv", [{k: row[k] for k in keys} for row in records])
    write_csv(args.output / "retencao_treino.csv", retention)
    by_hash = defaultdict(list)
    for row in records:
        by_hash[row["pixels_sha256"]].append(row)
    exact = [{
        "sha256": key, "images": [row["image"] for row in group],
        "cross_split": len({row["split"] for row in group}) > 1,
        "conflicting_labels": len({row["label"] for row in group}) > 1,
    } for key, group in by_hash.items() if len(group) > 1]
    similarity, near = {}, []
    for left, right in (("train", "train"), ("train", "test")):
        similarity[f"{left}/{right}"], pairs = near_pairs(records, thumbnails, left, right)
        near.extend(pairs)
    write_csv(args.output / "vizinhos.csv", near)
    counts = Counter(f"{row['split']}/{row['label']}" for row in records)
    dimensions = Counter(f"{row['width']}x{row['height']}" for row in records)
    audit = {
        "archive_bytes": args.archive.stat().st_size, "archive_sha256": digest,
        "zip_files": len(names), "other_entries": unlisted,
        "byte_identical_copies_excluded": copies, "weak_split_metadata": weak_splits,
        "missing_masks": sorted(images.keys() - masks.keys()),
        "orphan_masks": sorted(masks.keys() - images.keys()),
        "errors": errors, "split_label_counts": dict(sorted(counts.items())),
        "dimensions": dict(dimensions.most_common()),
        "image_modes": dict(Counter(row["image_mode"] for row in records)),
        "mask_modes": dict(Counter(row["mask_mode"] for row in records)),
        "mask_values": dict(Counter(row["mask_values"] for row in records)),
        "exact_duplicate_groups": exact, "near_pair_counts": similarity,
        "original_positive_area_percentiles": np.percentile(
            [row["mask_pixels"] for row in positives], [0, 10, 50, 90, 100]
        ).tolist(),
        "retention": {
            f"{w}x{h}": {
                "zero": sum(row[f"mask_{w}x{h}"] == 0 for row in positives),
                "one_to_four": sum(1 <= row[f"mask_{w}x{h}"] <= 4 for row in positives),
                "area_percentiles": np.percentile(
                    [row[f"mask_{w}x{h}"] for row in positives], [0, 10, 50, 90, 100]
                ).tolist(),
            } for w, h in SIZES
        },
    }
    write_json(args.output / "auditoria.json", audit)
    print(f"Audited {len(records)} pairs. Summary: {args.output / 'auditoria.json'}")


if __name__ == "__main__":
    main()
