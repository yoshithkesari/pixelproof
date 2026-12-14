"""PhotoGuard-EOT interactive Gradio web application (4 tabs).

Tabs:
1. Protect    - Immunize a photo with Plain PhotoGuard or EOT-hardened PGD
2. Test Edit  - Verify immunization against Stable Diffusion Inpainting after simulated
                post-processing (none, jpeg75, screenshot_sim, whatsapp_sim)
3. Robustness - Quick Plain vs. EOT comparison table & bar chart across transforms
4. Gallery    - Browse precomputed benchmark charts and edit grids from `results/` (no GPU needed)
"""

from __future__ import annotations

import csv
import inspect
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import matplotlib.pyplot as plt
from PIL import Image

import config
from benchmark import plot_robustness_figure
from edit_demo import compare, empty_cache, get_cached_inpaint_pipe
from metrics import lpips_distance, protection_ratio, psnr, ssim
from protect import AttackMode, get_cached_vae, protect, resize_pil, save_png

_MODEL_LOCK = threading.Lock()
_SUPPORTS_IMAGE_FORMAT = "format" in inspect.signature(gr.Image.__init__).parameters

MODE_LABELS: dict[str, AttackMode] = {
    "EOT-hardened (Survives JPEG / Screenshot / Resize)": "eot",
    "Plain PhotoGuard (Baseline)": "plain",
}

TEST_EDIT_TRANSFORMS: list[str] = [
    "none",
    "jpeg75",
    "screenshot_sim",
    "whatsapp_sim",
    "jpeg90",
    "jpeg50",
    "resize0.5",
    "blur",
    "noise",
]

LIMITATIONS_NOTE: str = (
    "> **Honest Limitations:** Adversarial photo immunization raises the cost of casual "
    "unauthorized AI editing, **not** an unbreakable cryptographic lock. Perturbations "
    "weaken under heavy recompression, aggressive cropping, diffusion-based purification "
    "(e.g., DiffPure), or newer foundation models (SDXL, Flux, proprietary cloud editors) "
    "that use different latent encoders. Always distribute the **lossless PNG** download."
)


def _image_kwargs(**kwargs: Any) -> dict[str, Any]:
    """Attach `format='png'` when supported by the installed Gradio 4+/5+ version."""
    if _SUPPORTS_IMAGE_FORMAT:
        kwargs.setdefault("format", "png")
    return kwargs


def _device_banner() -> str:
    """Return a concise Markdown status string showing the detected compute device."""
    device = config.get_device()
    if device == "cuda":
        import torch

        gpu_name = torch.cuda.get_device_name(0)
        return f"**Runtime Device:** `cuda` ({gpu_name}) &nbsp;|&nbsp; **HF Cache:** `{config.CACHE_DIR}`"
    return (
        f"**Runtime Device:** `cpu` *(Warning: no CUDA GPU detected — attacks and "
        f"inpainting will be very slow; switch Colab runtime to **T4 GPU**)*"
    )


def run_protect_tab(
    input_img: Optional[Image.Image],
    mode_label: str,
    eps: float,
    iters: int,
    n_samples: int,
    progress: gr.Progress = gr.Progress(),
) -> tuple[
    Image.Image,
    str,
    str,
    Optional[Image.Image],
    Optional[Image.Image],
    str,
]:
    """Run Tab 1 protection and return preview, PNG file path, metrics, and session state."""
    if input_img is None:
        raise gr.Error("Please upload an input photo first.")

    mode: AttackMode = MODE_LABELS.get(mode_label, "eot")
    orig_resized = resize_pil(input_img, max_side=config.MAX_SIDE)

    progress(0.0, desc="Loading Stable Diffusion VAE...")
    with _MODEL_LOCK:
        vae = get_cached_vae()

        def _cb(step_idx: int, total: int, loss_val: float) -> None:
            progress(
                step_idx / float(total),
                desc=f"PGD ({mode.upper()}) step {step_idx}/{total} — latent dist: {loss_val:.2f}",
            )

        protected_img = protect(
            orig_resized,
            mode=mode,
            eps=float(eps),
            step=config.STEP,
            iters=int(iters),
            n_samples=int(n_samples),
            seed=config.SEED,
            progress_callback=_cb,
            vae=vae,
        )
        p_ratio_clean = protection_ratio(vae, orig_resized, protected_img, "none")

    val_psnr = psnr(orig_resized, protected_img)
    val_ssim = ssim(orig_resized, protected_img)

    tmp_dir = Path(tempfile.mkdtemp(prefix="photoguard_eot_"))
    png_path = save_png(protected_img, tmp_dir / f"protected_{mode}.png")

    metrics_md = (
        f"### Protection Quality Summary\n"
        f"- **Mode:** `{mode.upper()}` (`eps={eps:.3f}`, `iters={int(iters)}`)\n"
        f"- **PSNR:** `{val_psnr:.2f} dB` *(higher = less visible noise; >28 dB is subtle)*\n"
        f"- **SSIM:** `{val_ssim:.4f}` *(closer to 1.0 = higher structural fidelity)*\n"
        f"- **Latent Protection Ratio (clean):** `{p_ratio_clean:.3f}` *(lower < 1.0 = stronger encoder disruption)*"
    )
    status_md = (
        f"Loaded **{mode.upper()}** protected image `{protected_img.size[0]}x{protected_img.size[1]}` "
        f"from Tab 1. Ready to test AI editing below."
    )
    return (
        protected_img,
        str(png_path),
        metrics_md,
        orig_resized,
        protected_img,
        status_md,
    )


def run_test_edit_tab(
    orig_state: Optional[Image.Image],
    prot_state: Optional[Image.Image],
    prompt: str,
    transform_name: str,
    mask_img: Optional[Image.Image],
    seed: int,
    progress: gr.Progress = gr.Progress(),
) -> tuple[Image.Image, Image.Image, str]:
    """Run Tab 2 side-by-side Stable Diffusion inpainting verification."""
    if orig_state is None or prot_state is None:
        raise gr.Error(
            "No protected image in session yet. Run Tab 1 ('1. Protect') first."
        )

    progress(0.1, desc="Loading Stable Diffusion Inpainting pipeline...")
    with _MODEL_LOCK:
        pipe = get_cached_inpaint_pipe()
        progress(
            0.35,
            desc=f"Running inpainting on Original vs. Protected ({transform_name})...",
        )
        edit_orig, edit_prot = compare(
            pipe=pipe,
            original=orig_state,
            protected=prot_state,
            prompt=prompt,
            transform_name=transform_name,
            mask=mask_img,
            seed=int(seed),
        )
        empty_cache()

    lpips_val = lpips_distance(edit_orig, edit_prot)
    progress(1.0, desc="Done.")

    lpips_line = (
        f"- **LPIPS Edit Disruption:** `{lpips_val:.4f}` *(higher = protected edit diverged more strongly from normal edit)*"
        if lpips_val is not None
        else "- **LPIPS Edit Disruption:** *unavailable*"
    )
    summary_md = (
        f"### Verification Result (`transform = {transform_name}`)\n"
        f"- **Prompt:** `{prompt.strip() or config.DEFAULT_EDIT_PROMPT}`\n"
        f"{lpips_line}"
    )
    return edit_orig, edit_prot, summary_md


def run_robustness_tab(
    orig_state: Optional[Image.Image],
    fallback_img: Optional[Image.Image],
    quick_iters: int,
    eps: float,
    progress: gr.Progress = gr.Progress(),
) -> tuple[list[list[Any]], Any]:
    """Run Tab 3 quick Plain vs. EOT robustness sweep across real-world transforms."""
    source_img = fallback_img if fallback_img is not None else orig_state
    if source_img is None:
        raise gr.Error(
            "Protect an image in Tab 1 first, or upload a photo in the optional input box."
        )

    orig_resized = resize_pil(source_img, max_side=config.MAX_SIDE)
    transforms_list = list(config.QUICK_ROBUSTNESS_TRANSFORMS)

    with _MODEL_LOCK:
        progress(0.05, desc="Loading VAE for robustness sweep...")
        vae = get_cached_vae()

        def _plain_cb(cur: int, tot: int, _: float) -> None:
            progress(0.05 + 0.35 * (cur / float(tot)), desc=f"Plain PGD {cur}/{tot}...")

        prot_plain = protect(
            orig_resized,
            mode="plain",
            eps=float(eps),
            step=config.STEP,
            iters=int(quick_iters),
            n_samples=1,
            seed=config.SEED,
            progress_callback=_plain_cb,
            vae=vae,
        )

        def _eot_cb(cur: int, tot: int, _: float) -> None:
            progress(0.40 + 0.45 * (cur / float(tot)), desc=f"EOT PGD {cur}/{tot}...")

        prot_eot = protect(
            orig_resized,
            mode="eot",
            eps=float(eps),
            step=config.STEP,
            iters=int(quick_iters),
            n_samples=config.N_SAMPLES,
            seed=config.SEED,
            progress_callback=_eot_cb,
            vae=vae,
        )

        progress(0.90, desc="Evaluating transforms...")
        records: list[dict[str, Any]] = []
        table_rows: list[list[Any]] = []
        for t_name in transforms_list:
            r_plain = protection_ratio(vae, orig_resized, prot_plain, t_name)
            r_eot = protection_ratio(vae, orig_resized, prot_eot, t_name)
            records.append(
                {"mode": "plain", "transform": t_name, "protection_ratio": r_plain}
            )
            records.append(
                {"mode": "eot", "transform": t_name, "protection_ratio": r_eot}
            )
            winner = "EOT" if r_eot <= r_plain else "Plain"
            table_rows.append(
                [t_name, round(r_plain, 4), round(r_eot, 4), round(r_plain - r_eot, 4), winner]
            )

    plt.close("all")
    fig = plot_robustness_figure(
        records,
        transforms_order=transforms_list,
        title=f"Quick Robustness Check ({int(quick_iters)} iters, eps={eps:.2f})",
    )
    progress(1.0, desc="Complete.")
    return table_rows, fig


def load_gallery_assets() -> tuple[list[tuple[str, str]], list[list[str]], str]:
    """Scan `results/` for precomputed benchmark charts, visual grids, and CSV metrics."""
    results_dir = config.RESULTS_DIR
    gallery_items: list[tuple[str, str]] = []

    if results_dir.exists():
        chart_file = results_dir / "benchmark.png"
        if chart_file.is_file():
            gallery_items.append((str(chart_file), "Overall Benchmark Bar Chart"))

        for grid_file in sorted(results_dir.glob("grid_*.png")):
            gallery_items.append((str(grid_file), grid_file.stem))

        # Include any other top-level PNGs in results/ not already listed
        seen = {Path(p) for p, _ in gallery_items}
        for other_png in sorted(results_dir.glob("*.png")):
            if other_png not in seen:
                gallery_items.append((str(other_png), other_png.name))

    csv_rows: list[list[str]] = []
    csv_file = results_dir / "benchmark.csv"
    if csv_file.is_file():
        with csv_file.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            all_rows = list(reader)
            # Skip header row because gr.Dataframe supplies column headers
            if len(all_rows) > 1:
                csv_rows = all_rows[1:]

    if gallery_items:
        info = f"Loaded **{len(gallery_items)}** precomputed result image(s) from `{results_dir}`."
    else:
        info = (
            f"No precomputed PNGs found in `{results_dir}` yet. "
            f"Add images to `samples/` and run `python benchmark.py` on Colab, then click **Refresh Gallery**."
        )
    return gallery_items, csv_rows, info


def build_app() -> gr.Blocks:
    """Construct the 4-tab Gradio Blocks interface."""
    with gr.Blocks(title="PhotoGuard-EOT") as demo:
        gr.Markdown(
            "# PhotoGuard-EOT: Robust Photo Immunization Against AI Editing\n"
            "Immunize personal photos against Stable Diffusion inpainting/img2img using "
            "**PhotoGuard's VAE encoder attack** (Salman et al., 2023) hardened with "
            "**Expectation over Transformation (EOT)** (Athalye et al., 2018) to survive "
            "screenshots, resizing, and JPEG recompression.\n\n"
            + _device_banner()
        )

        orig_state = gr.State(value=None)
        prot_state = gr.State(value=None)

        with gr.Tabs():
            # -----------------------------------------------------------------
            # Tab 1: Protect
            # -----------------------------------------------------------------
            with gr.Tab("1. Protect"):
                with gr.Row():
                    with gr.Column(scale=1):
                        in_img = gr.Image(type="pil", label="Upload Photo to Immunize")
                        mode_radio = gr.Radio(
                            choices=list(MODE_LABELS.keys()),
                            value=list(MODE_LABELS.keys())[0],
                            label="Protection Mode",
                        )
                        eps_slider = gr.Slider(
                            minimum=0.01,
                            maximum=0.12,
                            value=config.EPS,
                            step=0.01,
                            label="Perturbation Budget (eps, L-infinity in [0, 1])",
                        )
                        iters_slider = gr.Slider(
                            minimum=10,
                            maximum=200,
                            value=config.ITERS,
                            step=10,
                            label="PGD Iterations",
                        )
                        with gr.Accordion("Advanced EOT Settings", open=False):
                            nsamples_slider = gr.Slider(
                                minimum=1,
                                maximum=6,
                                value=config.N_SAMPLES,
                                step=1,
                                label="EOT Samples per Iteration (per-sample grad accumulation)",
                            )
                        protect_btn = gr.Button("Immunize Photo", variant="primary")

                    with gr.Column(scale=1):
                        out_img = gr.Image(
                            **_image_kwargs(
                                type="pil",
                                label="Protected Photo Preview (Lossless PNG)",
                                interactive=False,
                            )
                        )
                        png_download = gr.File(
                            label="Download Lossless Protected PNG (Do NOT convert to JPEG)"
                        )
                        protect_metrics_md = gr.Markdown(
                            "*Run protection to view PSNR, SSIM, and latent disruption metrics.*"
                        )

            # -----------------------------------------------------------------
            # Tab 2: Test Edit
            # -----------------------------------------------------------------
            with gr.Tab("2. Test Edit"):
                session_status_md = gr.Markdown(
                    "*No protected image loaded yet — run **1. Protect** first.*"
                )
                with gr.Row():
                    prompt_box = gr.Textbox(
                        value=config.DEFAULT_EDIT_PROMPT,
                        label="Malicious / Unauthorized Edit Prompt",
                        lines=2,
                    )
                    transform_dropdown = gr.Dropdown(
                        choices=TEST_EDIT_TRANSFORMS,
                        value="screenshot_sim",
                        label="Simulate Post-Processing Before AI Edit",
                    )
                with gr.Accordion("Optional Custom Inpaint Mask & Seed", open=False):
                    with gr.Row():
                        mask_upload = gr.Image(
                            type="pil",
                            label="Mask (White = region to edit; leave blank for central rectangle)",
                        )
                        seed_number = gr.Number(
                            value=config.SEED,
                            precision=0,
                            label="Random Seed",
                        )
                test_edit_btn = gr.Button("Run AI Edit on Original vs. Protected", variant="primary")

                with gr.Row():
                    orig_edit_out = gr.Image(
                        **_image_kwargs(
                            type="pil",
                            label="AI Edit on Original Photo (Unprotected)",
                            interactive=False,
                        )
                    )
                    prot_edit_out = gr.Image(
                        **_image_kwargs(
                            type="pil",
                            label="AI Edit on Protected Photo (After Simulated Transform)",
                            interactive=False,
                        )
                    )
                edit_summary_md = gr.Markdown()

            # -----------------------------------------------------------------
            # Tab 3: Robustness
            # -----------------------------------------------------------------
            with gr.Tab("3. Robustness"):
                gr.Markdown(
                    "Compare **Plain PhotoGuard** vs. **PhotoGuard-EOT** across real-world "
                    "degradations on the current photo (lower `protection_ratio` = stronger surviving defense)."
                )
                with gr.Row():
                    quick_iters_slider = gr.Slider(
                        minimum=5,
                        maximum=100,
                        value=25,
                        step=5,
                        label="Quick Sweep Iterations (lower = faster live check)",
                    )
                    quick_eps_slider = gr.Slider(
                        minimum=0.01,
                        maximum=0.12,
                        value=config.EPS,
                        step=0.01,
                        label="Perturbation Budget (eps)",
                    )
                with gr.Accordion("Optional Override Image (uses Tab 1 image if empty)", open=False):
                    robust_override_img = gr.Image(type="pil", label="Override Photo")
                robust_btn = gr.Button("Run Plain vs. EOT Robustness Check", variant="primary")

                robust_plot = gr.Plot(label="Latent Protection Ratio by Transform")
                robust_table = gr.Dataframe(
                    headers=[
                        "Transform",
                        "Plain Ratio",
                        "EOT Ratio",
                        "EOT Gain (Plain - EOT)",
                        "Stronger Mode",
                    ],
                    datatype=["str", "number", "number", "number", "str"],
                    interactive=False,
                    label="Per-Transform Latent Disruption Table (Lower Ratio = Stronger Protection)",
                )

            # -----------------------------------------------------------------
            # Tab 4: Gallery (works offline with zero GPU)
            # -----------------------------------------------------------------
            with gr.Tab("4. Gallery"):
                init_imgs, init_csv, init_info = load_gallery_assets()
                gallery_status_md = gr.Markdown(init_info)
                refresh_btn = gr.Button("Refresh Gallery from results/")
                gallery_view = gr.Gallery(
                    value=init_imgs,
                    label="Precomputed Benchmark Charts & Verification Grids",
                    columns=2,
                    height="auto",
                )
                gallery_csv = gr.Dataframe(
                    value=init_csv,
                    headers=[
                        "image",
                        "mode",
                        "transform",
                        "protection_ratio",
                        "psnr",
                        "ssim",
                        "clean_psnr",
                        "clean_ssim",
                    ],
                    interactive=False,
                    label="Benchmark CSV Summary (results/benchmark.csv)",
                )

        gr.Markdown(LIMITATIONS_NOTE)

        # Wire callbacks
        protect_btn.click(
            fn=run_protect_tab,
            inputs=[in_img, mode_radio, eps_slider, iters_slider, nsamples_slider],
            outputs=[
                out_img,
                png_download,
                protect_metrics_md,
                orig_state,
                prot_state,
                session_status_md,
            ],
        )

        test_edit_btn.click(
            fn=run_test_edit_tab,
            inputs=[
                orig_state,
                prot_state,
                prompt_box,
                transform_dropdown,
                mask_upload,
                seed_number,
            ],
            outputs=[orig_edit_out, prot_edit_out, edit_summary_md],
        )

        robust_btn.click(
            fn=run_robustness_tab,
            inputs=[orig_state, robust_override_img, quick_iters_slider, quick_eps_slider],
            outputs=[robust_table, robust_plot],
        )

        refresh_btn.click(
            fn=load_gallery_assets,
            inputs=[],
            outputs=[gallery_view, gallery_csv, gallery_status_md],
        )

    return demo


def main() -> None:
    """Launch the Gradio web app with request queueing and Colab public share URL."""
    demo = build_app()
    demo.queue()
    demo.launch(share=True)


if __name__ == "__main__":
    main()
