"""Image quality and adversarial protection metrics for PhotoGuard-EOT.

Includes:
- Visual fidelity between original and protected images: `psnr`, `ssim`
- Encoder-space disruption: `latent_distance`, `protection_ratio`
- Perceptual edit disruption (optional): `lpips_distance`
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import config
from protect import encode, pil_to_tensor, resize_pil
from transforms import apply_eval_transform

EvalTransformSpec = Union[str, Callable[[Image.Image], Image.Image]]

_CACHED_LPIPS: Optional[Any] = None
_CACHED_LPIPS_DEVICE: Optional[str] = None


def _align_rgb_pair(a: Image.Image, b: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Convert PIL images `a` and `b` to matching-shape uint8 RGB numpy arrays."""
    rgb_a = a.convert("RGB")
    rgb_b = b.convert("RGB")
    if rgb_b.size != rgb_a.size:
        rgb_b = rgb_b.resize(rgb_a.size, Image.Resampling.BICUBIC)
    return np.asarray(rgb_a, dtype=np.uint8), np.asarray(rgb_b, dtype=np.uint8)


def psnr(a: Image.Image, b: Image.Image) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two PIL images.

    Returns 100.0 if the two images are byte-identical to avoid infinite values
    in downstream CSVs, plots, and UI tables.
    """
    arr_a, arr_b = _align_rgb_pair(a, b)
    if np.array_equal(arr_a, arr_b):
        return 100.0
    val = float(peak_signal_noise_ratio(arr_a, arr_b, data_range=255))
    return 100.0 if np.isinf(val) else val


def ssim(a: Image.Image, b: Image.Image) -> float:
    """Compute multi-channel Structural Similarity Index (SSIM) in [-1, 1]."""
    arr_a, arr_b = _align_rgb_pair(a, b)
    min_side = min(arr_a.shape[0], arr_a.shape[1])
    win_size = min(7, min_side if min_side % 2 == 1 else max(3, min_side - 1))
    return float(
        structural_similarity(
            arr_a,
            arr_b,
            channel_axis=-1,
            data_range=255,
            win_size=win_size,
        )
    )


def gray_target_latent(
    vae: AutoencoderKL,
    size: tuple[int, int],
) -> torch.Tensor:
    """Compute the VAE posterior mean latent of a constant 0.5 gray image of `size` (W, H)."""
    w, h = size
    device = next(vae.parameters()).device
    with torch.no_grad():
        gray = torch.full((1, 3, h, w), 0.5, device=device, dtype=torch.float32)
        return encode(vae, gray).detach()


def latent_distance(
    vae: AutoencoderKL,
    img: Image.Image,
    target_latent: torch.Tensor,
) -> float:
    """Compute L2 norm ||encode(img) - target_latent||_2 in VAE latent space."""
    # Match spatial resolution expected by target_latent (8x downsampling in SD VAE)
    latent_h, latent_w = int(target_latent.shape[-2]), int(target_latent.shape[-1])
    # Fallback to image dims if a custom smoke VAE uses a different downsample factor
    rgb = img.convert("RGB")
    expected_size = (latent_w * 8, latent_h * 8)

    device = target_latent.device
    with torch.no_grad():
        x_try = pil_to_tensor(rgb).to(device=device, dtype=torch.float32)
        z_try = encode(vae, x_try)
        if z_try.shape[-2:] != target_latent.shape[-2:]:
            resized = rgb.resize(expected_size, Image.Resampling.BICUBIC)
            x_try = pil_to_tensor(resized).to(device=device, dtype=torch.float32)
            z_try = encode(vae, x_try)
        return float(torch.linalg.norm(z_try - target_latent).item())


def protection_ratio(
    vae: AutoencoderKL,
    original: Image.Image,
    protected: Image.Image,
    transform: EvalTransformSpec = "none",
) -> float:
    """Ratio of ||encode(T(protected)) - gray_target|| to ||encode(original) - gray_target||.

    Smaller values (< 1.0) indicate stronger surviving protection because the
    degraded protected image still maps close to the gray target latent.
    """
    orig_aligned = resize_pil(original, max_side=config.MAX_SIDE)
    prot_aligned = resize_pil(protected, max_side=config.MAX_SIDE)
    if prot_aligned.size != orig_aligned.size:
        prot_aligned = prot_aligned.resize(orig_aligned.size, Image.Resampling.BICUBIC)

    if isinstance(transform, str):
        prot_transformed = apply_eval_transform(prot_aligned, transform)
    else:
        prot_transformed = transform(prot_aligned)

    if prot_transformed.size != orig_aligned.size:
        prot_transformed = prot_transformed.resize(
            orig_aligned.size, Image.Resampling.BICUBIC
        )

    target = gray_target_latent(vae, orig_aligned.size)
    dist_orig = latent_distance(vae, orig_aligned, target)
    dist_prot = latent_distance(vae, prot_transformed, target)
    return float(dist_prot / max(dist_orig, 1e-8))


def lpips_distance(
    edit_original: Image.Image,
    edit_protected: Image.Image,
    net: str = "alex",
) -> Optional[float]:
    """Compute perceptual LPIPS distance between two edited images (higher = more disrupted).

    Returns `None` gracefully if `lpips` is not installed or weights cannot be fetched.
    """
    global _CACHED_LPIPS, _CACHED_LPIPS_DEVICE
    try:
        import lpips  # type: ignore[import-untyped]
    except ImportError:
        return None

    device = config.get_device()
    try:
        if _CACHED_LPIPS is None or _CACHED_LPIPS_DEVICE != device:
            model = lpips.LPIPS(net=net, verbose=False).to(device)
            model.eval()
            model.requires_grad_(False)
            _CACHED_LPIPS = model
            _CACHED_LPIPS_DEVICE = device
    except Exception:
        return None

    arr_a, arr_b = _align_rgb_pair(edit_original, edit_protected)
    t_a = (
        torch.from_numpy(arr_a.astype(np.float32) / 127.5 - 1.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )
    t_b = (
        torch.from_numpy(arr_b.astype(np.float32) / 127.5 - 1.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )
    with torch.no_grad():
        score = _CACHED_LPIPS(t_a, t_b)
    return float(score.item())
