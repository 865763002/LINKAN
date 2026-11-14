import inspect
import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2


def _normalization_transform(cfg):
    normalize = cfg.get("normalize", False)
    if not normalize or (isinstance(normalize, dict) and not normalize.get("enabled", True)):
        return None
    if isinstance(normalize, dict):
        mean = normalize.get("mean", [0.485, 0.456, 0.406])
        std = normalize.get("std", [0.229, 0.224, 0.225])
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return A.Normalize(mean=mean, std=std, max_pixel_value=255.0)


def _gaussian_noise(augmentation):
    probability = float(augmentation.get("gaussian_noise_p", 0.0))
    if probability <= 0:
        return None
    std_range = tuple(float(value) for value in augmentation.get("gaussian_noise_std_range", [0.01, 0.05]))
    if "std_range" in inspect.signature(A.GaussNoise).parameters:
        return A.GaussNoise(std_range=std_range, p=probability)
    var_limit = tuple((255.0 * value) ** 2 for value in std_range)
    return A.GaussNoise(var_limit=var_limit, p=probability)


def make_transform(cfg, train=False):
    """Build the original resize, crop, augmentation, and normalization chain."""
    resize = cfg["resize"]
    height, width = resize if isinstance(resize, (list, tuple)) else (resize, resize)
    steps = [A.Resize(int(height), int(width), interpolation=cv2.INTER_LINEAR)]
    crop = cfg.get("crop")
    if crop:
        crop_height, crop_width = crop if isinstance(crop, (list, tuple)) else (crop, crop)
        crop_cls = A.RandomCrop if train else A.CenterCrop
        steps.append(crop_cls(int(crop_height), int(crop_width)))

    augmentation = cfg.get("augmentation") or {}
    if train and augmentation.get("enabled", False):
        steps.extend(
            [
                A.HorizontalFlip(p=float(augmentation.get("hflip_p", 0.0))),
                A.VerticalFlip(p=float(augmentation.get("vflip_p", 0.0))),
                A.RandomRotate90(p=float(augmentation.get("rotate90_p", 0.0))),
            ]
        )
        affine_probability = float(augmentation.get("affine_p", 0.0))
        if affine_probability > 0:
            degrees = float(augmentation.get("rotation_degrees", 0.0))
            scale = tuple(float(value) for value in augmentation.get("scale_range", [1.0, 1.0]))
            steps.append(A.Affine(scale=scale, rotate=(-degrees, degrees), p=affine_probability))
        noise = _gaussian_noise(augmentation)
        if noise is not None:
            steps.append(noise)
        blur_probability = float(augmentation.get("gaussian_blur_p", 0.0))
        if blur_probability > 0:
            sigma = tuple(float(value) for value in augmentation.get("gaussian_blur_sigma_range", [0.5, 1.0]))
            steps.append(A.GaussianBlur(sigma_limit=sigma, p=blur_probability))
        brightness_probability = float(augmentation.get("brightness_contrast_p", 0.0))
        if brightness_probability > 0:
            steps.append(
                A.RandomBrightnessContrast(
                    brightness_limit=float(augmentation.get("brightness_limit", 0.0)),
                    contrast_limit=float(augmentation.get("contrast_limit", 0.0)),
                    p=brightness_probability,
                )
            )
        gamma_probability = float(augmentation.get("gamma_p", 0.0))
        if gamma_probability > 0:
            steps.append(
                A.RandomGamma(
                    gamma_limit=tuple(augmentation.get("gamma_limit", [100, 100])),
                    p=gamma_probability,
                )
            )

    normalize = _normalization_transform(cfg)
    if normalize is not None:
        steps.append(normalize)
    return A.Compose(steps)


__all__ = ["make_transform"]
