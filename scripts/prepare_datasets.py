import argparse
import hashlib
import json
import random
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_DATASETS = ["cvc", "busi", "glas", "brisc", "isic"]
GLAS_OFFICIAL_IDS = {
    "train": tuple(f"train_{index}" for index in range(1, 86)),
    "test": tuple(f"{part}_{index}" for part, count in (("testA", 60), ("testB", 20))
                  for index in range(1, count + 1)),
}


def natural_key(path):
    text = Path(path).stem
    parts = []
    buf = ""
    is_digit = None
    for ch in text:
        ch_is_digit = ch.isdigit()
        if is_digit is None or ch_is_digit == is_digit:
            buf += ch
        else:
            parts.append(int(buf) if is_digit else buf.lower())
            buf = ch
        is_digit = ch_is_digit
    if buf:
        parts.append(int(buf) if is_digit else buf.lower())
    return parts


def ensure_empty_dir(path, overwrite=False):
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite to rebuild it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def prepare_dataset_dir(path, overwrite=False):
    if path.exists() and overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_color(path):
    if Path(path).suffix.lower() in {".tif", ".tiff"}:
        image = tifffile.imread(str(path))
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3:
            if image.shape[0] in {3, 4} and image.shape[-1] not in {3, 4}:
                image = np.moveaxis(image, 0, -1)
            image = image[..., :3]
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            raise RuntimeError(f"Unsupported TIFF image shape: {path} {image.shape}")
        image = np.ascontiguousarray(image.astype(np.uint8))
        return image
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def read_mask(path):
    if Path(path).suffix.lower() in {".tif", ".tiff"}:
        mask = tifffile.imread(str(path))
        if mask.ndim == 3:
            mask = mask[..., 0]
        return np.ascontiguousarray(mask.astype(np.uint8))
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    return mask


def read_image_size(path):
    with Image.open(path) as image:
        return image.size[::-1]


def binarize_mask(mask):
    return (mask > 0).astype(np.uint8) * 255


def estimate_connected_dark_border_threshold(image, min_threshold=16, max_threshold=40, margin=6):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    dark_border = border[border <= max_threshold]
    if dark_border.size == 0:
        return int(min_threshold)
    threshold = int(np.percentile(dark_border, 95)) + int(margin)
    return int(np.clip(threshold, min_threshold, max_threshold))


def remove_connected_dark_border_from_mask(image, mask, threshold):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if threshold is None or int(threshold) <= 0:
        threshold = estimate_connected_dark_border_threshold(image)
    dark = (gray <= int(threshold)).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    border_labels = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    border_dark = np.isin(labels, border_labels) & (dark > 0)
    cleaned = mask.copy()
    cleaned[border_dark] = 0
    return cleaned


def write_pair(image, mask, image_out, mask_out, resize=None, clean_mask_border=False, mask_border_threshold=0):
    image_out.parent.mkdir(parents=True, exist_ok=True)
    mask_out.parent.mkdir(parents=True, exist_ok=True)
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image/mask shape mismatch for {image_out.name}: {image.shape[:2]} vs {mask.shape[:2]}")
    if clean_mask_border:
        mask = remove_connected_dark_border_from_mask(image, mask, mask_border_threshold)
    if resize:
        image = cv2.resize(image, (resize, resize), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (resize, resize), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(image_out), image)
    cv2.imwrite(str(mask_out), binarize_mask(mask))


def image_content_hash(path):
    """Hash decoded image pixels so duplicate images survive filename/encoding changes."""
    image = read_color(path)
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("utf-8"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def deduplicate_items_by_image(items, seen_hashes=None):
    kept = []
    skipped = []
    seen = set(seen_hashes or [])
    for item in items:
        sample_id, image_path = item[0], item[1]
        image_hash = image_content_hash(image_path)
        if image_hash in seen:
            skipped.append(
                {
                    "sample_id": sample_id,
                    "image": str(image_path),
                    "reason": "duplicate decoded image content",
                }
            )
            continue
        seen.add(image_hash)
        kept.append(item)
    return kept, skipped, seen


def split_items(items, test_ratio, seed):
    items = list(items)
    rng = random.Random(seed)
    rng.shuffle(items)
    n_test = max(1, int(round(len(items) * test_ratio))) if len(items) > 1 else 0
    test = sorted(items[:n_test], key=lambda x: x[0])
    train = sorted(items[n_test:], key=lambda x: x[0])
    return train, test


def split_items_by_group(items, test_ratio, seed):
    train_all, test_all = [], []
    groups = {}
    for item in items:
        groups.setdefault(item[3], []).append(item)
    for group_items in groups.values():
        train, test = split_items(group_items, test_ratio, seed)
        train_all.extend(train)
        test_all.extend(test)
    return sorted(train_all, key=lambda x: x[0]), sorted(test_all, key=lambda x: x[0])


def write_split(dataset_dir, split, items, resize=None, clean_mask_border=False, mask_border_threshold=0):
    image_dir = dataset_dir / split / "images"
    label_dir = dataset_dir / split / "labels"
    for sample_id, image_path, mask_path in items:
        image = read_color(image_path)
        mask = read_mask(mask_path)
        write_pair(
            image,
            mask,
            image_dir / f"{sample_id}.png",
            label_dir / f"{sample_id}.png",
            resize=resize,
            clean_mask_border=clean_mask_border,
            mask_border_threshold=mask_border_threshold,
        )


def write_isic_split(dataset_dir, split, items, resize=None):
    image_dir = dataset_dir / split / "images"
    label_dir = dataset_dir / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for sample_id, image_path, mask_path in items:
        mask = read_mask(mask_path)
        if resize:
            image = read_color(image_path)
            if image.shape[:2] != mask.shape[:2]:
                raise ValueError(f"ISIC shape mismatch for {sample_id}: {image.shape[:2]} vs {mask.shape[:2]}")
            image = cv2.resize(image, (resize, resize), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(image_dir / f"{sample_id}.jpg"), image)
            mask = cv2.resize(mask, (resize, resize), interpolation=cv2.INTER_NEAREST)
        else:
            shutil.copy2(image_path, image_dir / f"{sample_id}{image_path.suffix.lower()}")
        cv2.imwrite(str(label_dir / f"{sample_id}.png"), binarize_mask(mask))


def write_brisc_split(dataset_dir, split, items, resize=None):
    image_dir = dataset_dir / split / "images"
    label_dir = dataset_dir / split / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for sample_id, image_path, mask_path in items:
        mask = read_mask(mask_path)
        if resize:
            image = read_color(image_path)
            if image.shape[:2] != mask.shape[:2]:
                raise ValueError(f"BRISC shape mismatch for {sample_id}: {image.shape[:2]} vs {mask.shape[:2]}")
            image = cv2.resize(image, (resize, resize), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(image_dir / f"{sample_id}{image_path.suffix.lower()}"), image)
            mask = cv2.resize(mask, (resize, resize), interpolation=cv2.INTER_NEAREST)
        else:
            shutil.copy2(image_path, image_dir / f"{sample_id}{image_path.suffix.lower()}")
        cv2.imwrite(str(label_dir / f"{sample_id}.png"), binarize_mask(mask))


def prepare_cvc(raw_root, out_root, test_ratio, seed, resize=None, clean_mask_border=True, mask_border_threshold=0):
    image_dir = raw_root / "CVC-ClinicDB" / "Original"
    mask_dir = raw_root / "CVC-ClinicDB" / "Ground_Truth"
    items = []
    for image_path in sorted(image_dir.iterdir(), key=natural_key):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        mask_path = mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing CVC mask: {mask_path}")
        sample_id = image_path.stem
        items.append((sample_id, image_path, mask_path))
    train, test = split_items(items, test_ratio, seed)
    dataset_dir = out_root / "cvc"
    prepare_dataset_dir(dataset_dir)
    write_split(
        dataset_dir,
        "train",
        train,
        resize=resize,
        clean_mask_border=clean_mask_border,
        mask_border_threshold=mask_border_threshold,
    )
    write_split(
        dataset_dir,
        "test",
        test,
        resize=resize,
        clean_mask_border=clean_mask_border,
        mask_border_threshold=mask_border_threshold,
    )
    return {"dataset": "cvc", "train": len(train), "test": len(test)}


def collect_busi_items(raw_root):
    base = raw_root / "Dataset_BUSI_with_GT"
    items = []

    for category in ["benign", "malignant", "normal"]:
        category_dir = base / category
        image_paths = [
            p for p in category_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTS and "_mask" not in p.stem
        ]
        for image_path in sorted(image_paths, key=natural_key):
            stem = image_path.stem
            mask_paths = sorted(category_dir.glob(f"{stem}_mask*.png"), key=natural_key)
            if not mask_paths:
                raise FileNotFoundError(f"Missing BUSI mask for {image_path}")
            safe_stem = stem.replace(" ", "_").replace("(", "").replace(")", "")
            sample_id = f"{category}_{safe_stem}"
            items.append((sample_id, image_path, mask_paths, category))
    return items


def write_busi_split(dataset_dir, split, items, resize=None):
    image_dir = dataset_dir / split / "images"
    label_dir = dataset_dir / split / "labels"
    for sample_id, image_path, mask_paths, _ in items:
        image = read_color(image_path)
        merged = np.zeros(image.shape[:2], dtype=np.uint8)
        for mask_path in mask_paths:
            mask = read_mask(mask_path)
            if mask.shape[:2] != image.shape[:2]:
                raise ValueError(f"BUSI shape mismatch: {image_path} vs {mask_path}")
            merged = np.maximum(merged, binarize_mask(mask))
        write_pair(image, merged, image_dir / f"{sample_id}.png", label_dir / f"{sample_id}.png", resize=resize)


def prepare_busi(raw_root, out_root, test_ratio, seed, resize=None):
    items = collect_busi_items(raw_root)
    raw_count = len(items)
    items, skipped_duplicates, _ = deduplicate_items_by_image(items)
    train, test = split_items_by_group(items, test_ratio, seed)
    dataset_dir = out_root / "busi"
    prepare_dataset_dir(dataset_dir)
    write_busi_split(dataset_dir, "train", train, resize=resize)
    write_busi_split(dataset_dir, "test", test, resize=resize)
    return {
        "dataset": "busi",
        "raw": raw_count,
        "train": len(train),
        "test": len(test),
        "skipped_duplicates": len(skipped_duplicates),
        "skipped_duplicate_examples": skipped_duplicates[:10],
    }


def prepare_glas(raw_root, out_root, test_ratio, seed, resize=None):
    image_dir = raw_root / "GLAS" / "images"
    mask_dir = raw_root / "GLAS" / "labels"
    items = []
    for image_path in sorted(image_dir.iterdir(), key=natural_key):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        mask_path = mask_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing GLAS mask: {mask_path}")
        sample_id = image_path.stem
        items.append((sample_id, image_path, mask_path))
    train, test = split_items(items, test_ratio, seed)
    dataset_dir = out_root / "glas"
    prepare_dataset_dir(dataset_dir)
    write_split(dataset_dir, "train", train, resize=resize)
    write_split(dataset_dir, "test", test, resize=resize)
    return {"dataset": "glas", "train": len(train), "test": len(test)}


def prepare_glas_official(archive_path, out_root, resize=None):
    dataset_dir = out_root / "glas"
    if dataset_dir.exists():
        raise FileExistsError(f"{dataset_dir} already exists; choose a fresh --output-root for the official split")

    expected = {f"{sample_id}{suffix}.bmp" for ids in GLAS_OFFICIAL_IDS.values()
                for sample_id in ids for suffix in ("", "_anno")}
    with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=out_root) as scratch:
        members = {}
        for entry in archive.infolist():
            name = Path(entry.filename).name
            if entry.is_dir() or name not in expected:
                continue
            if name in members:
                raise ValueError(f"Duplicate official GlaS archive entry: {name}")
            members[name] = entry
        missing = sorted(expected - members.keys())
        if missing:
            raise ValueError(f"Official GlaS archive missing {len(missing)} files: {', '.join(missing[:8])}")

        staged = Path(scratch) / "glas"
        for split, ids in GLAS_OFFICIAL_IDS.items():
            for sample_id in ids:
                image_bytes = archive.read(members[f"{sample_id}.bmp"])
                mask_bytes = archive.read(members[f"{sample_id}_anno.bmp"])
                image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                mask = cv2.imdecode(np.frombuffer(mask_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None or mask is None or mask.ndim != 2 or not mask.any():
                    raise ValueError(f"Invalid official GlaS image or annotation: {sample_id}")
                write_pair(image, mask, staged / split / "images" / f"{sample_id}.png",
                           staged / split / "labels" / f"{sample_id}.png", resize=resize)

        validation = validate_dataset(Path(scratch), "glas")
        for split, ids in GLAS_OFFICIAL_IDS.items():
            if validation[split] != {"samples": len(ids), "empty_masks": 0}:
                raise ValueError(f"Invalid prepared GlaS split: {split}: {validation[split]}")
        staged.rename(dataset_dir)
    return {"dataset": "glas", "split": "official", "archive": str(archive_path),
            "train": 85, "test": 80, "test_a": 60, "test_b": 20}


def collect_brisc_split(raw_root, split):
    image_dir = raw_root / "BRISC" / "segmentation_task" / split / "images"
    mask_dir = raw_root / "BRISC" / "segmentation_task" / split / "masks"
    items = []
    for image_path in sorted(image_dir.iterdir(), key=natural_key):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        mask_path = mask_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing BRISC mask: {mask_path}")
        items.append((image_path.stem, image_path, mask_path))
    return items


def prepare_brisc(raw_root, out_root, resize=None):
    train = collect_brisc_split(raw_root, "train")
    test = collect_brisc_split(raw_root, "test")
    dataset_dir = out_root / "brisc"
    prepare_dataset_dir(dataset_dir)
    write_brisc_split(dataset_dir, "train", train, resize=resize)
    write_brisc_split(dataset_dir, "test", test, resize=resize)
    return {
        "dataset": "brisc",
        "raw_train": len(train),
        "raw_test": len(test),
        "train": len(train),
        "test": len(test),
    }


def find_existing_dir(*paths):
    for path in paths:
        if path is None:
            continue
        if path.exists() and path.is_dir():
            return path
        nested = path / path.name
        if nested.exists() and nested.is_dir():
            return nested
    return None


def collect_isic_items(image_dir, mask_dir=None):
    items = []
    missing_masks = []
    for image_path in sorted(image_dir.iterdir(), key=natural_key):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        sample_id = image_path.stem
        if mask_dir is None:
            missing_masks.append(image_path)
            continue
        mask_path = mask_dir / f"{sample_id}_segmentation.png"
        if not mask_path.exists():
            mask_path = mask_dir / f"{sample_id}.png"
        if not mask_path.exists():
            missing_masks.append(image_path)
            continue
        items.append((sample_id, image_path, mask_path))
    return items, missing_masks


def prepare_isic(raw_root, out_root, resize=None):
    train_image_dir = find_existing_dir(raw_root / "ISIC2018_Task1-2_Training_Input")
    test_image_dir = find_existing_dir(raw_root / "ISIC2018_Task1-2_Test_Input")
    test_mask_dir = find_existing_dir(raw_root / "ISIC2018_Task1_Test_GroundTruth")
    train_mask_dir = find_existing_dir(
        raw_root / "ISIC2018_Task1_Training_GroundTruth",
        raw_root / "ISIC2018_Task1_Training_GroundTruth" / "ISIC2018_Task1_Training_GroundTruth",
    )

    required_dirs = {
        "ISIC2018_Task1-2_Training_Input": train_image_dir,
        "ISIC2018_Task1-2_Test_Input": test_image_dir,
        "ISIC2018_Task1_Test_GroundTruth": test_mask_dir,
    }
    missing = [name for name, path in required_dirs.items() if path is None]
    if missing:
        raise FileNotFoundError(f"Missing ISIC raw directory/directories under {raw_root}: {missing}")

    train, missing_train_masks = collect_isic_items(train_image_dir, train_mask_dir)
    test, missing_test_masks = collect_isic_items(test_image_dir, test_mask_dir)
    if missing_test_masks:
        raise FileNotFoundError(f"Missing ISIC test masks: {len(missing_test_masks)} sample(s)")

    dataset_dir = out_root / "isic"
    prepare_dataset_dir(dataset_dir)
    for split in ["train", "test"]:
        (dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    if train:
        write_isic_split(dataset_dir, "train", train, resize=resize)
    write_isic_split(dataset_dir, "test", test, resize=resize)

    summary = {"dataset": "isic", "train": len(train), "test": len(test)}
    if missing_train_masks:
        summary["warning"] = (
            f"ISIC training masks were not found for {len(missing_train_masks)} image(s). "
            "Add ISIC2018_Task1_Training_GroundTruth to build a train split."
        )
    return summary


def validate_dataset(out_root, dataset):
    report = {}
    for split in ["train", "test"]:
        image_dir = out_root / dataset / split / "images"
        label_dir = out_root / dataset / split / "labels"
        image_files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS], key=natural_key)
        label_files = sorted(label_dir.glob("*.png"), key=natural_key)
        if len(image_files) != len(label_files):
            raise RuntimeError(f"{dataset}/{split}: image/label count mismatch")
        empty_masks = 0
        for image_path in image_files:
            label_path = label_dir / f"{image_path.stem}.png"
            if not label_path.exists():
                raise FileNotFoundError(f"Missing label: {label_path}")
            image_shape = read_image_size(image_path)
            mask = read_mask(label_path)
            if image_shape != mask.shape[:2]:
                raise RuntimeError(f"{dataset}/{split}/{image_path.name}: shape mismatch")
            values = set(np.unique(mask).tolist())
            if not values.issubset({0, 255}):
                raise RuntimeError(f"{dataset}/{split}/{image_path.name}: mask is not binary")
            if mask.max() == 0:
                empty_masks += 1
        report[split] = {"samples": len(image_files), "empty_masks": empty_masks}
    return report


def prepare_one_dataset(name, raw_root, out_root, args, resize):
    if name == "cvc":
        return prepare_cvc(
            raw_root,
            out_root,
            args.test_ratio,
            args.seed,
            resize=resize,
            clean_mask_border=args.clean_cvc_border,
            mask_border_threshold=args.cvc_border_threshold,
        )
    if name == "busi":
        return prepare_busi(raw_root, out_root, args.test_ratio, args.seed, resize=resize)
    if name == "glas":
        if args.glas_archive:
            return prepare_glas_official(args.glas_archive, out_root, resize=resize)
        return prepare_glas(raw_root, out_root, args.test_ratio, args.seed, resize=resize)
    if name == "brisc":
        return prepare_brisc(raw_root, out_root, resize=resize)
    if name == "isic":
        return prepare_isic(raw_root, out_root, resize=resize)
    raise ValueError(f"Unknown dataset: {name}")


def main():
    parser = argparse.ArgumentParser(description="Prepare raw medical segmentation datasets for LINKAN.")
    parser.add_argument("--raw-root", default="raw_data", help="Raw dataset root")
    parser.add_argument("--output-root", default="data", help="Output dataset root")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--glas-archive", type=Path, help="Build the official GlaS split from the original BMP ZIP")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Test split ratio for datasets without official test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resize", type=int, default=0, help="Optional offline square resize size. 0 keeps original sizes.")
    parser.add_argument(
        "--clean-cvc-border",
        dest="clean_cvc_border",
        action="store_true",
        default=True,
        help="Remove connected dark border regions from CVC masks only. Enabled by default.",
    )
    parser.add_argument(
        "--keep-cvc-border",
        dest="clean_cvc_border",
        action="store_false",
        help="Keep original CVC masks without dark-border cleanup.",
    )
    parser.add_argument(
        "--cvc-border-threshold",
        type=int,
        default=0,
        help="CVC dark-border threshold. 0 uses per-image adaptive estimation.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.glas_archive and ([name.lower() for name in args.datasets] != ["glas"] or args.overwrite):
        parser.error("--glas-archive requires --datasets glas and a fresh --output-root")

    raw_root = Path(args.raw_root)
    out_root = Path(args.output_root)
    resize = args.resize if args.resize > 0 else None
    if args.glas_archive and out_root.exists() and any(out_root.iterdir()):
        parser.error(f"{out_root} already exists; choose a fresh --output-root for the official split")
    out_root.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        dataset_dir = out_root / dataset.lower()
        if dataset_dir.exists() and args.overwrite:
            shutil.rmtree(dataset_dir)

    summaries = []
    for name in args.datasets:
        name = name.lower()
        summaries.append(prepare_one_dataset(name, raw_root, out_root, args, resize))

    validation = {item["dataset"]: validate_dataset(out_root, item["dataset"]) for item in summaries}
    manifest = {
        "raw_root": str(raw_root),
        "output_root": str(out_root),
        "test_ratio": None if args.glas_archive else args.test_ratio,
        "seed": None if args.glas_archive else args.seed,
        "resize": resize,
        "clean_cvc_border": args.clean_cvc_border,
        "cvc_border_threshold": args.cvc_border_threshold if args.clean_cvc_border else None,
        "summary": summaries,
        "validation": validation,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
