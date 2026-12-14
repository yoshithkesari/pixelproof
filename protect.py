"""PhotoGuard VAE encoder attack with Expectation over Transformation (EOT).

Clean-room PyTorch + Diffusers implementation of the encoder attack from
Salman et al. (2023), "Raising the Cost of Malicious AI-Powered Image Editing",
extended with EOT (Athalye et al., 2018) and per-sample gradient accumulation
to fit comfortably on a 16 GB Google Colab NVIDIA T4 GPU.
"""

from __future__ import annotations

import argparse
import io
import math
import random
from pathlib import Path
from typing import Callable, Literal, Optional, Union

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image
from tqdm import tqdm

import config
from transforms import (
    ATTACK_TRANSFORMS,
    apply_eval_transform,
    random_transform,
)

AttackMode = Literal["eot", "plain"]
ProgressCallback = Callable[[int, int, float], None]

_CACHED_VAE: Optional[AutoencoderKL] = None
_CACHED_VAE_DEVICE: Optional[str] = None


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible attacks."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_vae(device: Optional[str] = None) -> AutoencoderKL:
    """Load the Stable Diffusion VAE in fp32 eval mode with frozen parameters."""
    target_device = device or config.get_device()
    try:
        vae = AutoencoderKL.from_pretrained(
            config.VAE_MODEL,
            subfolder=config.VAE_SUBFOLDER,
            torch_dtype=torch.float32,
            cache_dir=config.CACHE_DIR,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load VAE '{config.VAE_MODEL}' (subfolder='{config.VAE_SUBFOLDER}') "
            f"from cache '{config.CACHE_DIR}'. On Google Colab, check internet access, "
            f"verify HF_HOME points to a writable directory, or update config.py. "
            f"Original error: {exc}"
        ) from exc

    vae = vae.to(target_device)
    vae.eval()
    vae.requires_grad_(False)
    return vae


def get_cached_vae(device: Optional[str] = None) -> AutoencoderKL:
    """Return a singleton cached VAE instance on `device`."""
    global _CACHED_VAE, _CACHED_VAE_DEVICE
    target_device = device or config.get_device()
    if _CACHED_VAE is None or _CACHED_VAE_DEVICE != target_device:
        _CACHED_VAE = load_vae(target_device)
        _CACHED_VAE_DEVICE = target_device
    return _CACHED_VAE


def clear_cached_vae() -> None:
    """Release the cached VAE reference so GPU memory can be reclaimed."""
    global _CACHED_VAE, _CACHED_VAE_DEVICE
    _CACHED_VAE = None
    _CACHED_VAE_DEVICE = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode(vae: AutoencoderKL, x: torch.Tensor) -> torch.Tensor:
    """Map an image tensor `x` in [0, 1] of shape (1, 3, H, W) to its posterior mean latent."""
    return vae.encode(x * 2.0 - 1.0).latent_dist.mean


def resize_pil(pil_img: Image.Image, max_side: int = config.MAX_SIDE) -> Image.Image:
    """Convert `pil_img` to RGB and resize so longest side = `max_side` (multiples of 8)."""
    if max_side < 8:
        raise ValueError(f"max_side must be >= 8, got {max_side}.")

    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    scale = float(max_side) / float(longest)

    new_w = max(8, int(round((w * scale) / 8.0)) * 8)
    new_h = max(8, int(round((h * scale) / 8.0)) * 8)

    if (new_w, new_h) != (w, h):
        return rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return rgb


def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to a float32 tensor of shape (1, 3, H, W) in [0, 1]."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def preprocess(pil_img: Image.Image, max_side: int = config.MAX_SIDE) -> torch.Tensor:
    """Resize `pil_img` (longest side = `max_side`, dims % 8 == 0) and return 1x3xHxW tensor."""
    resized = resize_pil(pil_img, max_side=max_side)
    return pil_to_tensor(resized)


def tensor_to_pil(
    x: torch.Tensor,
    orig_pil: Optional[Image.Image] = None,
    eps: Optional[float] = None,
) -> Image.Image:
    """Convert a 1x3xHxW float tensor in [0, 1] to an RGB PIL image.

    When `orig_pil` and `eps` are provided, uint8 quantization error is clipped
    so the final 8-bit PNG strictly satisfies ||adv - orig||_inf <= eps.
    """
    arr = (
        torch.clamp(x.detach(), 0.0, 1.0)
        .squeeze(0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    adv_i16 = np.rint(arr * 255.0).clip(0, 255).astype(np.int16)

    if orig_pil is not None and eps is not None:
        orig_i16 = np.asarray(orig_pil.convert("RGB"), dtype=np.int16)
        if orig_i16.shape == adv_i16.shape:
            max_delta = int(math.floor(eps * 255.0 + 1e-6))
            adv_i16 = np.clip(
                adv_i16, orig_i16 - max_delta, orig_i16 + max_delta
            ).clip(0, 255)

    return Image.fromarray(adv_i16.astype(np.uint8), mode="RGB")


def save_png(img: Image.Image, output_path: Union[str, Path]) -> Path:
    """Save a protected PIL image strictly as lossless PNG."""
    path = Path(output_path)
    if path.suffix.lower() != ".png":
        raise ValueError(
            f"Protected images must be saved as lossless '.png' files "
            f"to preserve adversarial perturbations (got '{path.suffix}')."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="PNG")
    return path


def protect(
    pil_img: Image.Image,
    mode: AttackMode = "eot",
    eps: float = config.EPS,
    step: float = config.STEP,
    iters: int = config.ITERS,
    n_samples: int = config.N_SAMPLES,
    seed: int = config.SEED,
    progress_callback: Optional[ProgressCallback] = None,
    vae: Optional[AutoencoderKL] = None,
    max_side: int = config.MAX_SIDE,
) -> Image.Image:
    """Immunize `pil_img` via PGD L-infinity encoder attack (Plain or EOT).

    Optimizes an L-infinity bounded perturbation around the preprocessed image
    to minimize ||encode(T(x_adv)) - encode(gray)||_2. In EOT mode, gradients are
    computed and accumulated one transform sample at a time to keep GPU VRAM low.
    """
    if mode not in ("eot", "plain"):
        raise ValueError(f"mode must be 'eot' or 'plain', got '{mode}'.")
    if eps <= 0.0 or eps > 1.0:
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    if step <= 0.0:
        raise ValueError(f"step must be > 0, got {step}.")
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    set_seed(seed)

    model = vae if vae is not None else get_cached_vae()
    device = next(model.parameters()).device

    orig_pil = resize_pil(pil_img, max_side=max_side)
    x_orig = pil_to_tensor(orig_pil).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        gray = torch.full_like(x_orig, 0.5)
        target_latent = encode(model, gray).detach()

    # Random PGD initialization inside the L-infinity epsilon ball
    init_delta = torch.empty_like(x_orig).uniform_(-eps, eps)
    x_adv = torch.clamp(x_orig + init_delta, 0.0, 1.0).detach()

    draws = 1 if mode == "plain" else n_samples

    for step_idx in range(iters):
        grad_accum = torch.zeros_like(x_orig)
        loss_accum = 0.0

        # Separate forward/backward pass per EOT draw to bound peak T4 memory
        for _ in range(draws):
            x_var = x_adv.detach().requires_grad_(True)
            x_t = x_var if mode == "plain" else random_transform(x_var)
            z = encode(model, x_t)
            loss = torch.linalg.norm(z - target_latent) / float(draws)
            loss.backward()

            if x_var.grad is None:
                raise RuntimeError("Gradient failed to flow through transform/VAE.")
            grad_accum.add_(x_var.grad.detach())
            loss_accum += float(loss.detach().item())

        with torch.no_grad():
            # Minimize distance to gray target latent -> descend along sign(grad)
            x_adv = x_adv - step * grad_accum.sign()
            x_adv = torch.max(torch.min(x_adv, x_orig + eps), x_orig - eps)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)

        if progress_callback is not None:
            progress_callback(step_idx + 1, iters, loss_accum)

    return tensor_to_pil(x_adv, orig_pil=orig_pil, eps=eps)


def _build_tiny_smoke_vae(device: str) -> AutoencoderKL:
    """Create a tiny random-weight AutoencoderKL so `--smoke` needs no downloads."""
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=16,
    ).to(device=device, dtype=torch.float32)
    vae.eval()
    vae.requires_grad_(False)
    return vae


def run_smoke_test() -> None:
    """Run a fast CPU/GPU-agnostic smoke test checking shapes, gradients, and bounds."""
    device = config.get_device()
    print(f"[smoke] Running PhotoGuard-EOT smoke test on device='{device}'...")
    set_seed(config.SEED)

    # 1. Generate a small non-square random RGB image
    rng = np.random.default_rng(config.SEED)
    rand_arr = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    sample_img = Image.fromarray(rand_arr, mode="RGB")

    # 2. Check default preprocess shape rounding (longest side = 512, % 8 == 0)
    t_512 = preprocess(sample_img)
    assert t_512.shape == (1, 3, 384, 512), f"Unexpected shape: {t_512.shape}"
    assert 0.0 <= float(t_512.min()) and float(t_512.max()) <= 1.0

    # 3. Check gradient flow through every attack-time transform
    x_small = preprocess(sample_img, max_side=64).to(device)
    for fn in [*ATTACK_TRANSFORMS, random_transform]:
        x_in = x_small.clone().detach().requires_grad_(True)
        x_out = fn(x_in)
        assert x_out.shape == x_in.shape, f"{fn.__name__} changed shape to {x_out.shape}"
        assert float(x_out.min()) >= -1e-6 and float(x_out.max()) <= 1.0 + 1e-6
        x_out.mean().backward()
        assert x_in.grad is not None, f"No gradient through {fn.__name__}"

    # 4. Check all non-differentiable evaluation transforms
    for name in config.EVAL_TRANSFORMS:
        out_pil = apply_eval_transform(sample_img, name)
        assert isinstance(out_pil, Image.Image) and out_pil.mode == "RGB"

    # 5. Run 2 iterations of Plain and EOT attacks against tiny in-memory VAE
    tiny_vae = _build_tiny_smoke_vae(device)
    orig_64 = resize_pil(sample_img, max_side=64)
    orig_np = np.asarray(orig_64, dtype=np.float32) / 255.0

    for mode in ("plain", "eot"):
        steps_seen: list[int] = []
        prot_img = protect(
            sample_img,
            mode=mode,
            eps=config.EPS,
            step=config.STEP,
            iters=2,
            n_samples=2,
            seed=config.SEED,
            progress_callback=lambda cur, tot, loss: steps_seen.append(cur),
            vae=tiny_vae,
            max_side=64,
        )
        assert prot_img.mode == "RGB" and prot_img.size == orig_64.size
        assert steps_seen == [1, 2], f"Progress callback mismatch: {steps_seen}"

        # Verify lossless PNG round-trip preserves exact L-inf bound
        buf = io.BytesIO()
        prot_img.save(buf, format="PNG")
        buf.seek(0)
        reloaded_np = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
        linf = float(np.max(np.abs(reloaded_np - orig_np)))
        assert linf <= config.EPS + 1e-6, (
            f"Mode '{mode}' exceeded eps={config.EPS}: L_inf={linf:.6f}"
        )
        print(f"[smoke] mode='{mode}' passed (size={prot_img.size}, L_inf={linf:.4f} <= {config.EPS})")

    print("[smoke] SMOKE TEST PASSED.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PhotoGuard-EOT: Immunize photos against Stable Diffusion editing."
    )
    parser.add_argument("--smoke", action="store_true", help="Run tiny 2-iter smoke test.")
    parser.add_argument("--input", type=str, help="Path to input image (.jpg/.png).")
    parser.add_argument("--output", type=str, help="Output lossless .png path.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["eot", "plain"],
        default="eot",
        help="Attack mode: 'eot' (robust) or 'plain' (standard PhotoGuard).",
    )
    parser.add_argument("--eps", type=float, default=config.EPS, help="L-inf budget in [0, 1].")
    parser.add_argument("--step", type=float, default=config.STEP, help="PGD step size.")
    parser.add_argument("--iters", type=int, default=config.ITERS, help="PGD iterations.")
    parser.add_argument(
        "--n-samples", type=int, default=config.N_SAMPLES, help="EOT draws per step."
    )
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for `protect.py`."""
    args = _parse_args()
    if args.smoke:
        run_smoke_test()
        return

    if not args.input or not args.output:
        raise SystemExit(
            "Error: --input and --output are required unless --smoke is specified.\n"
            "Example: python protect.py --input photo.jpg --output protected.png --mode eot --iters 100"
        )

    in_path = Path(args.input)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input image not found: {in_path}")

    pil_img = Image.open(in_path).convert("RGB")
    device = config.get_device()
    print(f"Protecting '{in_path}' on device='{device}' (mode={args.mode}, iters={args.iters})...")

    pbar = tqdm(total=args.iters, desc=f"PGD ({args.mode})", unit="iter")

    def _on_step(cur: int, total: int, loss: float) -> None:
        pbar.set_postfix(latent_dist=f"{loss:.3f}")
        pbar.update(1)

    try:
        protected = protect(
            pil_img,
            mode=args.mode,
            eps=args.eps,
            step=args.step,
            iters=args.iters,
            n_samples=args.n_samples,
            seed=args.seed,
            progress_callback=_on_step,
        )
    finally:
        pbar.close()

    saved = save_png(protected, args.output)
    print(f"Saved lossless protected PNG to '{saved}'.")


if __name__ == "__main__":
    main()
