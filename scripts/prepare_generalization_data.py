"""Prepare the complete Kvasir-SEG and ETIS cohorts as external test data."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.experiment import file_sha256, write_json
from src.data.generalization import EXTERNAL_DATASETS, PREPARATION_VERSION, load_external_pairs, rgb_digest


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
ARCHIVES = {"kvasir": "kvasir-seg.zip", "etis": "ETIS-LaribPolypDB.rar"}


def check_members(names):
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ValueError(f"Unsafe archive member: {name}")


def extract_archive(archive, destination):
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as stream:
            check_members(stream.namelist())
            stream.extractall(destination)
        return
    # Windows bsdtar supports this RAR directly; Linux can use unrar/7z.
    candidates = [
        ("tar", ["-tf", str(archive)], ["-xf", str(archive), "-C", str(destination)]),
        ("unrar", ["lb", str(archive)], ["x", "-idq", "-o-", str(archive), str(destination) + "/"]),
        ("7z", ["l", "-ba", "-slt", str(archive)], ["x", "-y", str(archive), f"-o{destination}"]),
    ]
    failures = []
    for executable, listing, extraction in candidates:
        command = shutil.which(executable)
        if not command and executable == "unrar":
            windows_path = Path("C:/Program Files/WinRAR/UnRAR.exe")
            command = str(windows_path) if windows_path.is_file() else None
        if not command:
            continue
        result = subprocess.run([command, *listing], capture_output=True, text=True)
        if result.returncode:
            failures.append(result.stderr.strip() or result.stdout.strip())
            continue
        names = (line[7:] for line in result.stdout.splitlines() if line.startswith("Path = ")) if executable == "7z" else result.stdout.splitlines()
        check_members(names)
        subprocess.run([command, *extraction], check=True, capture_output=True)
        return
    raise RuntimeError(f"Cannot extract {archive}. Install unrar or 7z. Details: {failures}")


def index_files(directory, mask_prefix=""):
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    indexed = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if not path.stem.startswith(mask_prefix):
            raise ValueError(f"Unexpected filename: {path}")
        sample_id = path.stem[len(mask_prefix):]
        if not sample_id or sample_id in indexed:
            raise ValueError(f"Duplicate or empty sample ID: {path}")
        indexed[sample_id] = path
    return indexed


def collect_pairs(extracted, name):
    if name == "kvasir":
        base = extracted / "Kvasir-SEG"
        images, labels = index_files(base / "images"), index_files(base / "masks")
    else:
        base = extracted / "ETIS-LaribPolypDB"
        images = index_files(base / "ETIS-LaribPolypDB")
        labels = index_files(base / "Ground Truth", mask_prefix="p")
    if images.keys() != labels.keys():
        raise ValueError(f"Unpaired {name} data: missing masks={sorted(images.keys() - labels.keys())[:10]}, "
                         f"extra masks={sorted(labels.keys() - images.keys())[:10]}")
    if len(images) != EXTERNAL_DATASETS[name]:
        raise ValueError(f"Expected {EXTERNAL_DATASETS[name]} {name} pairs, found {len(images)}")
    return [(key, images[key], labels[key]) for key in sorted(images)]


def cvc_reference(data_root):
    reference = {}
    records = []
    for split in ("train", "test"):
        paths = sorted((data_root / "cvc" / split / "images").glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"CVC {split} images are required for the exact-overlap audit under {data_root}")
        for path in paths:
            with Image.open(path) as image:
                digest = rgb_digest(np.asarray(image.convert("RGB")))
            reference.setdefault(digest, []).append(str(path.relative_to(data_root)))
            records.append((str(path.relative_to(data_root)), file_sha256(path)))
    signature = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    return reference, {"cvc_images_checked": len(records), "cvc_image_files_signature": signature,
                       "comparison": "sha256_of_original_decoded_RGB_shape_and_pixels",
                       "limitation": "Exact duplicates only; resized, edited and near-duplicate frames are not detected."}


def prepare_dataset(name, raw_root, data_root, reference, audit):
    archive = (raw_root / ARCHIVES[name]).resolve()
    archive_hash = file_sha256(archive)
    destination = data_root / name
    if destination.exists():
        _, _, verified = load_external_pairs(data_root, name)
        if verified["source_archive"]["sha256"] != archive_hash:
            raise ValueError(f"{destination} was prepared from a different archive; use a new --data-root.")
        if verified["cvc_overlap_audit"]["cvc_image_files_signature"] != audit["cvc_image_files_signature"]:
            raise ValueError(f"CVC reference changed since preparing {destination}; use a new --data-root.")
        print(f"[Verified existing] {name}: {EXTERNAL_DATASETS[name]} pairs", flush=True)
        return
    with tempfile.TemporaryDirectory(prefix=f".prepare_{name}_", dir=data_root) as temporary:
        temporary = Path(temporary)
        extracted = temporary / "source"
        extracted.mkdir()
        extract_archive(archive, extracted)
        pairs = collect_pairs(extracted, name)
        staged = temporary / name
        image_dir, label_dir = staged / "test" / "images", staged / "test" / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        records, overlaps, pixel_hashes = [], [], []
        sizes = Counter()
        for index, (sample_id, image_path, label_path) in enumerate(pairs, 1):
            with Image.open(image_path) as source:
                if source.mode != "RGB":
                    raise ValueError(f"Expected an 8-bit RGB source image: {image_path} ({source.mode})")
                image = np.asarray(source)
            with Image.open(label_path) as source:
                mask = np.asarray(source.convert("L"))
            if image.shape[:2] != mask.shape or image.dtype != np.uint8:
                raise ValueError(f"Image/mask shape or dtype mismatch: {image_path}, {label_path}")
            # Kvasir masks are JPEG: >0 would turn compression noise into foreground.
            binary = (mask > 127).astype(np.uint8) * 255
            foreground = int(np.count_nonzero(binary))
            if foreground == 0 or foreground == binary.size:
                raise ValueError(f"Empty or full foreground mask: {label_path}")
            image_out, label_out = image_dir / f"{sample_id}.png", label_dir / f"{sample_id}.png"
            Image.fromarray(image).save(image_out)
            Image.fromarray(binary).save(label_out)
            # Verify lossless conversion and the exact binary-mask contract.
            with Image.open(image_out) as output:
                if not np.array_equal(np.asarray(output), image):
                    raise ValueError(f"PNG changed image pixels: {image_out}")
            with Image.open(label_out) as output:
                if not np.array_equal(np.asarray(output), binary):
                    raise ValueError(f"PNG changed mask pixels: {label_out}")
            digest = rgb_digest(image)
            pixel_hashes.append(digest)
            if digest in reference:
                overlaps.append({"sample_id": sample_id, "cvc_images": reference[digest]})
            sizes[f"{image.shape[1]}x{image.shape[0]}"] += 1
            records.append({
                "sample_id": sample_id,
                "source_image": image_path.relative_to(extracted).as_posix(),
                "source_label": label_path.relative_to(extracted).as_posix(),
                "height": image.shape[0], "width": image.shape[1],
                "foreground_pixels": foreground, "rgb_sha256": digest,
                "image_sha256": file_sha256(image_out), "label_sha256": file_sha256(label_out),
            })
            if index % 100 == 0 or index == len(pairs):
                print(f"[Prepare] {name}: {index}/{len(pairs)}", flush=True)
        if overlaps:
            raise ValueError(f"Exact CVC overlap detected; no external cohort published: {overlaps[:10]}")
        duplicate_hashes = {digest for digest, count in Counter(pixel_hashes).items() if count > 1}
        duplicate_groups = [
            {"sample_ids": [r["sample_id"] for r in records if r["rgb_sha256"] == digest],
             "distinct_label_count": len({r["label_sha256"] for r in records if r["rgb_sha256"] == digest})}
            for digest in sorted(duplicate_hashes)
        ]
        manifest = {
            "preparation_version": PREPARATION_VERSION, "dataset": name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "split": "external_test", "samples": len(records),
            "source_archive": {"name": archive.name, "sha256": archive_hash},
            "conversion": {"images": "lossless RGB PNG at original resolution", "mask_threshold": ">127",
                           "labels": "uint8 PNG with values 0 and 255", "resize": None, "border_cleanup": False},
            "quality_control": {"status": "pass", "empty_masks": 0, "full_masks": 0,
                                "shape_mismatches": 0, "size_counts": dict(sizes),
                                "duplicate_image_count": len(pixel_hashes) - len(set(pixel_hashes)),
                                "duplicate_image_groups": duplicate_groups},
            "cvc_overlap_audit": {**audit, "exact_overlap_count": 0}, "pairs": records,
        }
        write_json(staged / "manifest.json", manifest)
        load_external_pairs(temporary, name)
        staged.rename(destination)
    print(f"[PASS] {name}: {len(records)} pairs -> {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "raw_data")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--datasets", nargs="+", choices=EXTERNAL_DATASETS, default=list(EXTERNAL_DATASETS))
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    reference, audit = cvc_reference(data_root)
    for name in args.datasets:
        prepare_dataset(name, args.raw_root.resolve(), data_root, reference, audit)


if __name__ == "__main__":
    main()
