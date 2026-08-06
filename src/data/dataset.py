import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:
    cv2 = None


DATASET_API_VERSION = 3


def read_rgb_image(path):
    """Read an image in the single RGB convention used by the framework."""
    if cv2 is not None:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is not None:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    try:
        with Image.open(path) as img:
            return np.array(img.convert("RGB"))
    except Exception:
        return None


def read_gray_image(path):
    if cv2 is not None:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            return image

    try:
        with Image.open(path) as img:
            return np.array(img.convert("L"))
    except Exception:
        return None


class SalObjDataset(Dataset):
    """Segmentation dataset with one mask per image."""

    def __init__(self, img_name_list, lbl_name_list, transform=None):
        if len(img_name_list) != len(lbl_name_list):
            raise ValueError("Image and label lists must have the same length.")
        self.img_name_list = img_name_list
        self.lbl_name_list = lbl_name_list
        self.transform = transform

    def __len__(self):
        return len(self.img_name_list)

    @staticmethod
    def _image_to_tensor(image):
        if torch.is_tensor(image):
            tensor = image.float()
            if tensor.ndim == 3 and tensor.shape[0] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)
            if not torch.is_floating_point(image):
                tensor = tensor / 255.0
            elif tensor.numel():
                min_value = tensor.detach().amin().item()
                max_value = tensor.detach().amax().item()
                if min_value >= 0.0 and max_value > 2.0:
                    tensor = tensor / 255.0
            return tensor.contiguous()

        array = np.asarray(image)
        original_dtype = array.dtype
        if array.ndim == 2:
            array = array[:, :, None]
        if array.ndim != 3:
            raise ValueError(f"Image must be HWC or CHW with 3 dimensions, got shape: {array.shape}")
        if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
            chw = array
        else:
            chw = array.transpose(2, 0, 1)
        tensor = torch.from_numpy(np.ascontiguousarray(chw)).float()
        if np.issubdtype(original_dtype, np.integer):
            tensor = tensor / 255.0
        elif tensor.numel():
            min_value = tensor.amin().item()
            max_value = tensor.amax().item()
            if min_value >= 0.0 and max_value > 2.0:
                tensor = tensor / 255.0
        return tensor.contiguous()

    @staticmethod
    def _label_to_tensor(label):
        if torch.is_tensor(label):
            tensor = label.float()
            if tensor.ndim == 3:
                if tensor.shape[0] == 1:
                    tensor = tensor.squeeze(0)
                elif tensor.shape[-1] == 1:
                    tensor = tensor.squeeze(-1)
                else:
                    tensor = tensor[0]
        else:
            array = np.asarray(label)
            if array.ndim == 3:
                array = array[:, :, 0] if array.shape[-1] == 1 else array[0]
            tensor = torch.from_numpy(np.ascontiguousarray(array)).float()

        max_value = tensor.detach().amax().item() if tensor.numel() else 0.0
        threshold = 0.5 if max_value <= 1.0 else 127.5
        return (tensor > threshold).float().unsqueeze(0).contiguous()

    def __getitem__(self, idx):
        image_path = self.img_name_list[idx]
        image = read_rgb_image(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        label_path = self.lbl_name_list[idx]
        if not os.path.exists(label_path):
            raise ValueError(f"Label file does not exist: {label_path}")
        label = read_gray_image(label_path)
        if label is None:
            raise ValueError(f"Cannot read label: {label_path}")

        if self.transform is not None:
            transformed = self.transform(image=image, mask=label)
            image = transformed["image"]
            label = transformed["mask"]

        return {
            "image": self._image_to_tensor(image),
            "label": self._label_to_tensor(label),
            "image_path": image_path,
            "label_path": label_path,
        }


def collect_paired_dirs(
    img_dir: str,
    label_dir: str,
    image_ext: str,
    label_ext: str = None,
    validate_files: bool = True,
    manifest_path: str = None,
):
    images, labels = [], []
    skipped = []
    label_ext = label_ext or image_ext
    if manifest_path:
        with open(manifest_path, "r", encoding="utf-8-sig") as stream:
            names = [line.strip() for line in stream if line.strip() and not line.lstrip().startswith("#")]
        if not names:
            raise ValueError(f"Split manifest is empty: {manifest_path}")
        if len(names) != len(set(names)):
            raise ValueError(f"Split manifest contains duplicate entries: {manifest_path}")
        if any(os.path.isabs(name) or os.path.basename(name) != name for name in names):
            raise ValueError(f"Split manifest must contain image filenames only: {manifest_path}")
        image_paths = [os.path.join(img_dir, name) for name in names]
    else:
        image_paths = sorted(glob_files(img_dir, image_ext))

    for image_path in image_paths:
        if not image_path.lower().endswith(str(image_ext).lower()):
            skipped.append((image_path, f"unexpected image extension, expected {image_ext}"))
            continue
        if not os.path.exists(image_path):
            skipped.append((image_path, "missing image"))
            continue
        label_name = os.path.splitext(os.path.basename(image_path))[0] + label_ext
        label_path = os.path.join(label_dir, label_name)
        if not os.path.exists(label_path):
            skipped.append((image_path, "missing label"))
            continue
        if validate_files:
            if read_rgb_image(image_path) is None:
                skipped.append((image_path, "unreadable image"))
                continue
            if read_gray_image(label_path) is None:
                skipped.append((label_path, "unreadable label"))
                continue

        images.append(image_path)
        labels.append(label_path)

    if skipped:
        print(f"Skipped {len(skipped)} invalid sample(s) under {img_dir}.")
        for path, reason in skipped[:5]:
            print(f"  - {reason}: {path}")
        if len(skipped) > 5:
            print(f"  ... {len(skipped) - 5} more")
        if manifest_path:
            raise RuntimeError(f"Split manifest validation failed: {manifest_path}")
    return images, labels


def glob_files(directory: str, extension: str):
    import glob

    return glob.glob(os.path.join(directory, f"*{extension}"))
