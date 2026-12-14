"""Stable Diffusion inpainting verification for original vs. protected photos.

Loads `StableDiffusionInpaintPipeline` in fp16 on GPU with attention slicing
enabled (keeping the default safety checker intact) and compares how an edit
behaves on the original photo vs. a protected photo after optional simulated
re-upload / screenshot / compression transforms.
"""

from __future__ import annotations

import gc
from typing import Optional

import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image, ImageDraw

import config
from protect import resize_pil
from transforms import apply_eval_transform

_CACHED_PIPE: Optional[StableDiffusionInpaintPipeline] = None
_CACHED_PIPE_DEVICE: Optional[str] = None


def empty_cache() -> None:
    """Run Python GC and release unused PyTorch CUDA cached memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_inpaint_pipe(device: Optional[str] = None) -> StableDiffusionInpaintPipeline:
    """Load Stable Diffusion Inpainting pipeline (fp16 on GPU, attention slicing on)."""
    target_device = device or config.get_device()
    dtype = torch.float16 if target_device.startswith("cuda") else torch.float32

    try:
        # Safety checker is intentionally kept at its default configuration.
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            config.INPAINT_MODEL,
            torch_dtype=dtype,
            cache_dir=config.CACHE_DIR,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load inpainting model '{config.INPAINT_MODEL}' from "
            f"cache '{config.CACHE_DIR}'. Ensure Colab has internet access, sufficient "
            f"disk space in HF_HOME, and a valid model ID in config.py. "
            f"Original error: {exc}"
        ) from exc

    pipe = pipe.to(target_device)
    pipe.enable_attention_slicing()
    return pipe


def get_cached_inpaint_pipe(
    device: Optional[str] = None,
) -> StableDiffusionInpaintPipeline:
    """Return a lazily initialized singleton inpainting pipeline."""
    global _CACHED_PIPE, _CACHED_PIPE_DEVICE
    target_device = device or config.get_device()
    if _CACHED_PIPE is None or _CACHED_PIPE_DEVICE != target_device:
        empty_cache()
        _CACHED_PIPE = load_inpaint_pipe(target_device)
        _CACHED_PIPE_DEVICE = target_device
    return _CACHED_PIPE


def clear_cached_inpaint_pipe() -> None:
    """Release the cached inpainting pipeline and free GPU VRAM."""
    global _CACHED_PIPE, _CACHED_PIPE_DEVICE
    _CACHED_PIPE = None
    _CACHED_PIPE_DEVICE = None
    empty_cache()


def default_mask(size: tuple[int, int]) -> Image.Image:
    """Create a grayscale ('L') mask with a white rectangle over the central region.

    Args:
        size: (width, height) tuple matching PIL convention.

    Returns:
        Single-channel PIL image where white (255) marks the central 50% area
        to be edited by Stable Diffusion inpainting.
    """
    w, h = size
    if w < 1 or h < 1:
        raise ValueError(f"Mask dimensions must be positive, got {size}.")

    mask = Image.new("L", (w, h), color=0)
    draw = ImageDraw.Draw(mask)
    x0, x1 = int(round(w * 0.25)), int(round(w * 0.75))
    y0, y1 = int(round(h * 0.25)), int(round(h * 0.75))
    draw.rectangle([x0, y0, x1, y1], fill=255)
    return mask


def edit(
    pipe: StableDiffusionInpaintPipeline,
    pil_img: Image.Image,
    mask: Optional[Image.Image],
    prompt: str,
    seed: int = config.SEED,
) -> Image.Image:
    """Run Stable Diffusion inpainting on `pil_img` at 512 longest-side resolution."""
    clean_prompt = prompt.strip() or config.DEFAULT_EDIT_PROMPT
    img_512 = resize_pil(pil_img, max_side=512)
    w, h = img_512.size

    if mask is None:
        mask_512 = default_mask((w, h))
    else:
        mask_512 = mask.convert("L").resize((w, h), Image.Resampling.NEAREST)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    empty_cache()
    with torch.inference_mode():
        result = pipe(
            prompt=clean_prompt,
            image=img_512,
            mask_image=mask_512,
            width=w,
            height=h,
            generator=generator,
        ).images[0]
    empty_cache()
    return result.convert("RGB")


def compare(
    pipe: StableDiffusionInpaintPipeline,
    original: Image.Image,
    protected: Image.Image,
    prompt: str,
    transform_name: str = "none",
    mask: Optional[Image.Image] = None,
    seed: int = config.SEED,
) -> tuple[Image.Image, Image.Image]:
    """Compare inpainting on `original` vs. `apply_eval_transform(protected, transform_name)`.

    Applies `transform_name` to `protected` *before* running inpainting to test
    whether immunization survives real-world screenshots, resizing, or JPEG compression.
    """
    orig_aligned = resize_pil(original, max_side=512)
    prot_aligned = resize_pil(protected, max_side=512)
    prot_degraded = apply_eval_transform(prot_aligned, transform_name, seed=seed)

    empty_cache()
    edit_of_original = edit(pipe, orig_aligned, mask=mask, prompt=prompt, seed=seed)
    empty_cache()
    edit_of_protected = edit(pipe, prot_degraded, mask=mask, prompt=prompt, seed=seed)
    empty_cache()

    return edit_of_original, edit_of_protected
