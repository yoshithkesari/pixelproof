"""Differentiable EOT transforms and non-differentiable PIL evaluation transforms.

Attack-time transforms (`t_*` and `random_transform`) operate on PyTorch float
tensors of shape (1, 3, H, W) in [0, 1] while preserving gradient flow for EOT
(Athalye et al., 2018), including BPDA straight-through JPEG compression.

Evaluation transforms (`apply_eval_transform`) operate on PIL Images without
gradients to simulate real-world post-processing (JPEG recompression, resizing,
screenshots, and messaging apps).
"""

from __future__ import annotations

import io
import math
import random
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

import config

TensorTransform = Callable[[torch.Tensor], torch.Tensor]


def _validate_image_tensor(x: torch.Tensor) -> tuple[int, int]:
    """Validate that `x` has shape (1, 3, H, W) and return (H, W)."""
    if x.ndim != 4 or x.shape[0] != 1 or x.shape[1] != 3:
        raise ValueError(
            f"Expected tensor of shape (1, 3, H, W), got {tuple(x.shape)}."
        )
    return int(x.shape[2]), int(x.shape[3])


# ---------------------------------------------------------------------------
# Differentiable Attack-Time Transforms: (1, 3, H, W) in [0, 1] -> (1, 3, H, W)
# ---------------------------------------------------------------------------
def t_resize(x: torch.Tensor) -> torch.Tensor:
    """Downscale by a random factor in [0.5, 0.9] and bilinearly upscale back."""
    h, w = _validate_image_tensor(x)
    scale = random.uniform(0.5, 0.9)
    h_small = max(1, int(round(h * scale)))
    w_small = max(1, int(round(w * scale)))

    down = F.interpolate(
        x, size=(h_small, w_small), mode="bilinear", align_corners=False
    )
    up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
    return torch.clamp(up, 0.0, 1.0)


def t_blur(x: torch.Tensor) -> torch.Tensor:
    """Apply differentiable 2D Gaussian blur with kernel 3 or 5 and sigma in [0.3, 1.2]."""
    h, w = _validate_image_tensor(x)
    kernel_size = random.choice((3, 5))
    sigma = random.uniform(0.3, 1.2)

    coords = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - (
        kernel_size - 1
    ) / 2.0
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    weight = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)

    pad = kernel_size // 2
    pad_mode = "reflect" if (h > pad and w > pad) else "replicate"
    padded = F.pad(x, (pad, pad, pad, pad), mode=pad_mode)
    blurred = F.conv2d(padded, weight, groups=3)
    return torch.clamp(blurred, 0.0, 1.0)


def t_noise(x: torch.Tensor) -> torch.Tensor:
    """Add zero-mean Gaussian noise with std in [0.005, 0.02], clamped to [0, 1]."""
    _validate_image_tensor(x)
    std = random.uniform(0.005, 0.02)
    noisy = x + torch.randn_like(x) * std
    return torch.clamp(noisy, 0.0, 1.0)


def t_jpeg(x: torch.Tensor) -> torch.Tensor:
    """Apply real PIL JPEG compression (quality 50-95) with straight-through BPDA gradient.

    Forward pass outputs the exact JPEG-decoded image `y`; backward pass uses the
    identity Jacobian via `x + (y - x).detach()`.
    """
    _validate_image_tensor(x)
    quality = random.randint(50, 95)

    x_detached = torch.clamp(x.detach(), 0.0, 1.0)
    arr_u8 = (
        (x_detached.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0)
        .round()
        .clip(0, 255)
        .astype(np.uint8)
    )
    pil_img = Image.fromarray(arr_u8, mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    decoded_pil = Image.open(buf).convert("RGB")

    y_arr = np.asarray(decoded_pil, dtype=np.float32) / 255.0
    y = (
        torch.from_numpy(y_arr)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=x.device, dtype=x.dtype)
    )
    return x + (y - x).detach()


def t_crop_resize(x: torch.Tensor) -> torch.Tensor:
    """Randomly crop 85-100% of the image area and bilinearly resize back to (H, W)."""
    h, w = _validate_image_tensor(x)
    area_fraction = random.uniform(0.85, 1.0)
    side_scale = math.sqrt(area_fraction)

    crop_h = max(1, min(h, int(round(h * side_scale))))
    crop_w = max(1, min(w, int(round(w * side_scale))))

    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)

    cropped = x[:, :, top : top + crop_h, left : left + crop_w]
    resized = F.interpolate(
        cropped, size=(h, w), mode="bilinear", align_corners=False
    )
    return torch.clamp(resized, 0.0, 1.0)


# Configurable registry of attack-time EOT transforms
ATTACK_TRANSFORMS: list[TensorTransform] = [
    t_resize,
    t_blur,
    t_noise,
    t_jpeg,
    t_crop_resize,
]


def random_transform(
    x: torch.Tensor,
    weights: Optional[Sequence[float]] = None,
    transforms: Optional[Sequence[TensorTransform]] = None,
) -> torch.Tensor:
    """Apply 0, 1, or 2 randomly sampled differentiable transforms to `x`.

    Args:
        x: Float tensor of shape (1, 3, H, W) in [0, 1].
        weights: Optional non-negative sampling weights matching `transforms`.
        transforms: Optional custom sequence of differentiable transforms; defaults
            to `ATTACK_TRANSFORMS`.

    Returns:
        Transformed tensor of shape (1, 3, H, W) in [0, 1] with gradient flow intact.
    """
    _validate_image_tensor(x)
    pool = list(transforms) if transforms is not None else list(ATTACK_TRANSFORMS)
    if not pool:
        return x

    if weights is not None:
        if len(weights) != len(pool):
            raise ValueError(
                f"Length of weights ({len(weights)}) must match transforms ({len(pool)})."
            )
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("Transform weights must be non-negative and sum > 0.")
        probs = [float(w) for w in weights]
    else:
        probs = [1.0] * len(pool)

    # Pick 0 (identity), 1, or 2 transforms; cap at pool size
    max_k = min(2, len(pool))
    k_choices = list(range(max_k + 1))
    k_probs = [0.15, 0.50, 0.35][: max_k + 1]
    k = random.choices(k_choices, weights=k_probs, k=1)[0]
    if k == 0:
        return x

    # Weighted sampling without replacement so distinct degradations compose cleanly
    chosen: list[TensorTransform] = []
    remaining_pool = list(pool)
    remaining_probs = list(probs)
    for _ in range(k):
        if sum(remaining_probs) <= 0:
            break
        idx = random.choices(
            range(len(remaining_pool)), weights=remaining_probs, k=1
        )[0]
        chosen.append(remaining_pool.pop(idx))
        remaining_probs.pop(idx)

    out = x
    for fn in chosen:
        out = fn(out)
    return out


# ---------------------------------------------------------------------------
# Non-Differentiable PIL Evaluation Transforms
# ---------------------------------------------------------------------------
def _pil_jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """Encode and decode an RGB PIL image as JPEG at the given quality."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out.load()
    return out


def apply_eval_transform(
    img: Image.Image,
    name: str,
    seed: int = config.SEED,
) -> Image.Image:
    """Apply a named real-world post-processing transform to a PIL image.

    Supported names:
        - "none": unmodified RGB copy
        - "jpeg90", "jpeg75", "jpeg50": PIL JPEG compression at quality 90/75/50
        - "resize0.5": 0.5x downscale round-trip back to original dimensions
        - "blur": Gaussian blur (radius=1.0)
        - "noise": additive Gaussian noise (std=0.015)
        - "screenshot_sim": rescale in [0.75, 1.25] round-trip + JPEG quality 85
        - "whatsapp_sim": downscale longest side to <=1280 + JPEG quality 70
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    key = name.strip().lower()

    if key == "none":
        return rgb.copy()
    if key == "jpeg90":
        return _pil_jpeg_roundtrip(rgb, quality=90)
    if key == "jpeg75":
        return _pil_jpeg_roundtrip(rgb, quality=75)
    if key == "jpeg50":
        return _pil_jpeg_roundtrip(rgb, quality=50)
    if key == "resize0.5":
        small = rgb.resize(
            (max(1, int(round(w * 0.5))), max(1, int(round(h * 0.5)))),
            Image.Resampling.BILINEAR,
        )
        return small.resize((w, h), Image.Resampling.BILINEAR)
    if key == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=1.0))
    if key == "noise":
        rng = np.random.default_rng(seed)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        noisy = np.clip(arr + rng.normal(0.0, 0.015, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).round().astype(np.uint8), mode="RGB")
    if key == "screenshot_sim":
        rng = np.random.default_rng(seed)
        # Draw rescale factor in [0.75, 1.25] away from exact 1.0 to ensure resampling
        scale = float(
            rng.uniform(0.75, 0.90)
            if rng.random() < 0.5
            else rng.uniform(1.10, 1.25)
        )
        scaled = rgb.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BICUBIC,
        )
        roundtrip = scaled.resize((w, h), Image.Resampling.BICUBIC)
        return _pil_jpeg_roundtrip(roundtrip, quality=85)
    if key == "whatsapp_sim":
        longest = max(w, h)
        if longest > 1280:
            ratio = 1280.0 / float(longest)
            resized = rgb.resize(
                (max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))),
                Image.Resampling.LANCZOS,
            )
        else:
            resized = rgb
        return _pil_jpeg_roundtrip(resized, quality=70)

    valid = ", ".join(config.EVAL_TRANSFORMS)
    raise ValueError(f"Unknown eval transform '{name}'. Valid options: {valid}.")
