"""Benchmark PhotoGuard (plain) vs. PhotoGuard-EOT across real-world transforms.

Outputs:
- `results/protected/`: cached lossless PNGs so reruns skip already-protected images
- `results/benchmark.csv`: per-image, per-mode, per-transform metrics (protection_ratio, PSNR, SSIM)
- `results/benchmark.png`: grouped bar chart comparing Plain vs. EOT protection_ratio
- `results/grid_<idx>_<name>.png`: visual editing comparison grids for up to 3 sample images
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

import config
from edit_demo import clear_cached_inpaint_pipe, edit, empty_cache, get_cached_inpaint_pipe
from metrics import protection_ratio, psnr, ssim
from protect import AttackMode, clear_cached_vae, get_cached_vae, protect, resize_pil, save_png
from transforms import apply_eval_transform

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODES: tuple[AttackMode, AttackMode] = ("plain", "eot")


def discover_samples(samples_dir: Path, limit: int | None = None) -> list[Path]:
    """Return sorted image paths from `samples_dir`, optionally capped at `limit`."""
    if not samples_dir.exists():
        return []
    files = sorted(
        p
        for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if limit is not None and limit > 0:
        return files[:limit]
    return files


def get_or_create_protected(
    img_path: Path,
    orig_pil: Image.Image,
    mode: AttackMode,
    iters: int,
    eps: float,
    n_samples: int,
    seed: int,
    cache_dir: Path = config.PROTECTED_CACHE_DIR,
) -> Image.Image:
    """Load cached protected PNG if available, otherwise run `protect()` and cache it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    eps_tag = f"{eps:.3f}".replace(".", "p")
    cache_name = f"{img_path.stem}_{mode}_iters{iters}_eps{eps_tag}.png"
    cache_path = cache_dir / cache_name

    if cache_path.is_file():
        return Image.open(cache_path).convert("RGB")

    vae = get_cached_vae()
    protected = protect(
        orig_pil,
        mode=mode,
        eps=eps,
        step=config.STEP,
        iters=iters,
        n_samples=n_samples,
        seed=seed,
        vae=vae,
    )
    save_png(protected, cache_path)
    return protected


def plot_robustness_figure(
    records: Sequence[dict[str, Any]],
    transforms_order: Sequence[str] = config.EVAL_TRANSFORMS,
    title: str = "Plain PhotoGuard vs. PhotoGuard-EOT across Transforms",
) -> plt.Figure:
    """Build a grouped matplotlib bar chart of `protection_ratio` (lower = stronger)."""
    plain_means: list[float] = []
    plain_stds: list[float] = []
    eot_means: list[float] = []
    eot_stds: list[float] = []

    for t_name in transforms_order:
        p_vals = [
            float(r["protection_ratio"])
            for r in records
            if r["mode"] == "plain" and r["transform"] == t_name
        ]
        e_vals = [
            float(r["protection_ratio"])
            for r in records
            if r["mode"] == "eot" and r["transform"] == t_name
        ]
        plain_means.append(float(np.mean(p_vals)) if p_vals else 0.0)
        plain_stds.append(float(np.std(p_vals)) if len(p_vals) > 1 else 0.0)
        eot_means.append(float(np.mean(e_vals)) if e_vals else 0.0)
        eot_stds.append(float(np.std(e_vals)) if len(e_vals) > 1 else 0.0)

    x = np.arange(len(transforms_order))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    bars_plain = ax.bar(
        x - width / 2,
        plain_means,
        width,
        yerr=plain_stds if any(s > 0 for s in plain_stds) else None,
        capsize=3,
        label="Plain PhotoGuard",
        color="#6baed6",
        edgecolor="#2171b5",
    )
    bars_eot = ax.bar(
        x + width / 2,
        eot_means,
        width,
        yerr=eot_stds if any(s > 0 for s in eot_stds) else None,
        capsize=3,
        label="PhotoGuard-EOT (Ours)",
        color="#fd8d3c",
        edgecolor="#d94701",
    )

    ax.axhline(
        1.0,
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label="Unprotected Baseline (1.0)",
    )
    ax.set_ylabel("Protection Ratio  (Lower = Stronger Immunization)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(transforms_order, rotation=25, ha="right")
    ymax = max([1.15, *plain_means, *eot_means]) * 1.15
    ax.set_ylim(0.0, ymax)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")

    for bars in (bars_plain, bars_eot):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    return fig


def save_csv(records: Sequence[dict[str, Any]], csv_path: Path) -> None:
    """Write benchmark metrics rows to `csv_path`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image",
        "mode",
        "transform",
        "protection_ratio",
        "psnr",
        "ssim",
        "clean_psnr",
        "clean_ssim",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def build_comparison_grid(
    img_name: str,
    orig_pil: Image.Image,
    prot_plain: Image.Image,
    prot_eot: Image.Image,
    transforms_order: Sequence[str],
    prompt: str,
    seed: int,
    out_path: Path,
) -> Path:
    """Generate and save a visual grid showing original, protected, and AI edits per transform."""
    pipe = get_cached_inpaint_pipe()
    edit_orig = edit(pipe, orig_pil, mask=None, prompt=prompt, seed=seed)

    n_rows = len(transforms_order)
    col_titles = [
        "Original",
        "Edit of Original",
        "Protected (Plain + T)",
        "Edit of Plain (+ T)",
        "Protected (EOT + T)",
        "Edit of EOT (+ T)",
    ]
    fig, axes = plt.subplots(
        n_rows,
        len(col_titles),
        figsize=(3.0 * len(col_titles), 2.9 * n_rows),
        dpi=130,
        squeeze=False,
    )

    for row_idx, t_name in enumerate(transforms_order):
        plain_t = apply_eval_transform(prot_plain, t_name, seed=seed)
        eot_t = apply_eval_transform(prot_eot, t_name, seed=seed)

        edit_plain = edit(pipe, plain_t, mask=None, prompt=prompt, seed=seed)
        edit_eot = edit(pipe, eot_t, mask=None, prompt=prompt, seed=seed)

        row_imgs = [orig_pil, edit_orig, plain_t, edit_plain, eot_t, edit_eot]
        for col_idx, cell_img in enumerate(row_imgs):
            ax = axes[row_idx][col_idx]
            ax.imshow(np.asarray(cell_img.convert("RGB")))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(t_name, fontsize=10, fontweight="bold", rotation=90)

    fig.suptitle(
        f"PhotoGuard-EOT Verification Grid — {img_name}\nPrompt: \"{prompt}\"",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="PNG")
    plt.close(fig)
    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PhotoGuard vs. PhotoGuard-EOT benchmark across transforms."
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=config.ITERS,
        help=f"PGD iterations per image (default: {config.ITERS}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of images from samples/ to evaluate.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=config.EPS,
        help=f"L-infinity budget (default: {config.EPS}).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=config.N_SAMPLES,
        help=f"EOT transform draws per step (default: {config.N_SAMPLES}).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=config.DEFAULT_EDIT_PROMPT,
        help="Inpainting prompt used for visual verification grids.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--skip-grids",
        action="store_true",
        help="Skip Stable Diffusion inpainting grids (compute VAE CSV + bar chart only).",
    )
    return parser.parse_args()


def main() -> None:
    """Run full benchmark pipeline."""
    args = _parse_args()
    sample_paths = discover_samples(config.SAMPLES_DIR, limit=args.limit)
    if not sample_paths:
        raise SystemExit(
            f"No sample images found in '{config.SAMPLES_DIR}'.\n"
            f"Add one or more .jpg/.png photos to '{config.SAMPLES_DIR}' and rerun:\n"
            f"  python benchmark.py --iters {args.iters}"
        )

    device = config.get_device()
    print(
        f"Benchmarking {len(sample_paths)} image(s) on device='{device}' "
        f"(iters={args.iters}, eps={args.eps})..."
    )

    vae = get_cached_vae()
    records: list[dict[str, Any]] = []
    cached_pairs: list[tuple[Path, Image.Image, Image.Image, Image.Image]] = []

    for img_path in tqdm(sample_paths, desc="Images", unit="img"):
        raw_pil = Image.open(img_path).convert("RGB")
        orig_pil = resize_pil(raw_pil, max_side=config.MAX_SIDE)

        prot_by_mode: dict[AttackMode, Image.Image] = {}
        for mode in MODES:
            prot_img = get_or_create_protected(
                img_path=img_path,
                orig_pil=orig_pil,
                mode=mode,
                iters=args.iters,
                eps=args.eps,
                n_samples=args.n_samples,
                seed=args.seed,
            )
            prot_by_mode[mode] = prot_img
            clean_p = psnr(orig_pil, prot_img)
            clean_s = ssim(orig_pil, prot_img)

            for t_name in config.EVAL_TRANSFORMS:
                p_ratio = protection_ratio(vae, orig_pil, prot_img, t_name)
                degraded = apply_eval_transform(prot_img, t_name, seed=args.seed)
                records.append(
                    {
                        "image": img_path.name,
                        "mode": mode,
                        "transform": t_name,
                        "protection_ratio": round(p_ratio, 4),
                        "psnr": round(psnr(orig_pil, degraded), 2),
                        "ssim": round(ssim(orig_pil, degraded), 4),
                        "clean_psnr": round(clean_p, 2),
                        "clean_ssim": round(clean_s, 4),
                    }
                )

        cached_pairs.append(
            (img_path, orig_pil, prot_by_mode["plain"], prot_by_mode["eot"])
        )

    csv_path = config.RESULTS_DIR / "benchmark.csv"
    save_csv(records, csv_path)
    print(f"Wrote metrics table to '{csv_path}'.")

    chart_path = config.RESULTS_DIR / "benchmark.png"
    fig = plot_robustness_figure(records, transforms_order=config.EVAL_TRANSFORMS)
    fig.savefig(chart_path, format="PNG")
    plt.close(fig)
    print(f"Wrote bar chart to '{chart_path}'.")

    if args.skip_grids:
        print("Skipping visual edit grids (--skip-grids enabled).")
        return

    # Free VAE before loading fp16 SD Inpainting pipeline to stay well within T4 16 GB VRAM
    clear_cached_vae()
    empty_cache()

    grid_targets = cached_pairs[:3]
    print(f"Generating inpainting comparison grids for {len(grid_targets)} image(s)...")
    try:
        for idx, (img_path, orig_pil, prot_plain, prot_eot) in enumerate(
            grid_targets, start=1
        ):
            grid_path = config.RESULTS_DIR / f"grid_{idx}_{img_path.stem}.png"
            build_comparison_grid(
                img_name=img_path.name,
                orig_pil=orig_pil,
                prot_plain=prot_plain,
                prot_eot=prot_eot,
                transforms_order=config.EVAL_TRANSFORMS,
                prompt=args.prompt,
                seed=args.seed,
                out_path=grid_path,
            )
            print(f"Saved grid {idx}/{len(grid_targets)} -> '{grid_path}'.")
    finally:
        clear_cached_inpaint_pipe()


if __name__ == "__main__":
    main()
