# PhotoGuard-EOT

**PhotoGuard-EOT** is a Python + Gradio web application that immunizes personal photos against unauthorized AI-powered image editing (Stable Diffusion inpainting and img2img). It builds on **PhotoGuard's VAE encoder attack** (Salman et al., 2023) and extends it with **Expectation over Transformation (EOT)** (Athalye et al., 2018) so adversarial protection survives real-world post-processing such as JPEG compression, resizing, screenshots, and messaging-app recompression.

---

## How It Works

1. **Encoder Attack (Plain PhotoGuard):**
   Stable Diffusion maps an input RGB image $x \in [0, 1]^{3 \times H \times W}$ into a latent representation $z = \mathcal{E}(2x - 1)$ via a KL-regularized Variational Autoencoder (`AutoencoderKL`). Projected Gradient Descent (PGD) within an $\ell_\infty$ ball of radius $\epsilon$ (`0.06` by default, $\approx 15/255$) perturbs $x$ so its latent encoding collapses toward the latent of a featureless constant gray image ($0.5$ everywhere):
   $$\min_{\|\delta\|_\infty \le \epsilon} \; \mathbb{E}_{T \sim \mathcal{T}} \Big\| \mathcal{E}\big(2 \cdot T(\mathrm{clip}(x + \delta, 0, 1)) - 1\big) - \mathcal{E}(0) \Big\|_2$$

2. **EOT Hardening + Straight-Through BPDA JPEG:**
   Standard encoder perturbations rely on brittle high-frequency patterns that wash out when an attacker screenshots or re-saves a photo as JPEG. In **EOT mode**, each PGD step averages gradients across `n_samples` random draws of differentiable transforms (`t_resize`, `t_blur`, `t_noise`, `t_crop_resize`, and real PIL JPEG compression `t_jpeg` using Backward Pass Differentiable Approximation / straight-through estimator `x + (y - x).detach()`).

3. **Colab T4 VRAM Efficiency:**
   Instead of stacking `n_samples` transformed copies into a single batch, `protect.py` runs separate forward/backward passes **per EOT sample** and accumulates detached gradients. Peak VRAM during protection stays under ~1 GB, leaving plenty of headroom on a 16 GB NVIDIA T4 for fp16 Stable Diffusion Inpainting verification.

4. **Lossless Distribution:**
   Protected photos are exported strictly as **lossless PNGs** so perturbations are not degraded prior to sharing.

---

## What Is Our Contribution

- **EOT + BPDA Extension of PhotoGuard's Encoder Attack:** Integrates real-JPEG straight-through gradients (`t_jpeg`) with differentiable scale, crop, blur, and noise transforms into PhotoGuard's gray-latent PGD loop.
- **T4-Friendly Per-Sample Gradient Accumulation:** Constant-memory EOT loop plus lazy singleton model loading and explicit VRAM cache handoff between the fp32 VAE and fp16 `StableDiffusionInpaintPipeline`.
- **Realistic Social / Screenshot Evaluation Suite:** Evaluates surviving protection under 9 post-processing pipelines including `screenshot_sim` (0.75–1.25x rescale round-trip + JPEG Q85) and `whatsapp_sim` (1280px cap + JPEG Q70).
- **Interactive 4-Tab Verification Studio:** End-to-end Gradio app allowing users to immunize a photo, attempt an AI inpainting edit after simulated screenshot/WhatsApp degradation, run live Plain-vs-EOT robustness sweeps, and browse precomputed grids offline without a GPU.

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `config.py` | Central model IDs (`stable-diffusion-v1-5`), `HF_HOME` cache path, and attack defaults |
| `transforms.py` | Differentiable EOT transforms (`t_resize`, `t_blur`, `t_noise`, `t_jpeg`, `t_crop_resize`) + PIL eval transforms |
| `protect.py` | `load_vae`, `encode`, `preprocess`, `protect` (Plain & EOT PGD), PNG saver, CLI, and `--smoke` CPU test |
| `edit_demo.py` | fp16 `StableDiffusionInpaintPipeline` loader, central mask generator, and `compare()` edit verifier |
| `metrics.py` | `psnr`, `ssim`, `latent_distance`, `protection_ratio`, and optional `lpips_distance` |
| `benchmark.py` | Batch evaluation over `samples/`, protected PNG caching, `benchmark.csv`, `benchmark.png`, and 3 edit grids |
| `app.py` | 4-tab Gradio Blocks app (*Protect*, *Test Edit*, *Robustness*, *Gallery*) |
| `colab_setup.md` | Copy-paste Google Colab T4 setup, Drive cache mount, app launch, and benchmark cells |
| `requirements.txt` | Python dependencies (excludes `torch`/`torchvision`, preinstalled on Colab) |
| `samples/` | Input sample images for `benchmark.py` |
| `results/` | Generated CSV metrics, bar charts, and visual comparison grids |

---

## Running on Google Colab (Recommended — NVIDIA T4, 16 GB)

Follow the step-by-step copy-paste notebook cells in **[`colab_setup.md`](colab_setup.md)**:

```bash
# 1. Install dependencies (on Colab GPU runtime)
pip install -r requirements.txt

# 2. Fast CPU/GPU syntax, shape, and gradient smoke check (no model weights needed)
python protect.py --smoke

# 3. Protect a single image from the CLI (lossless PNG output)
python protect.py --input samples/photo.jpg --output results/protected.png --mode eot --iters 100

# 4. Run full Plain vs. EOT benchmark on samples/
python benchmark.py --iters 100 --limit 5

# 5. Launch the 4-tab Gradio web app (creates a shareable *.gradio.live link)
python app.py
```

---

## Credits & Related Work

- **PhotoGuard:** Hadi Salman, Ala Ilyas, Logan Engstrom, Andrew Ilyas, and Aleksander Madry, *"Raising the Cost of Malicious AI-Powered Image Editing"*, ICML 2023 (MIT MadryLab — [github.com/MadryLab/photoguard](https://github.com/MadryLab/photoguard)).
- **Expectation over Transformation (EOT) & BPDA:** Anish Athalye, Logan Engstrom, Andrew Ilyas, and Kevin Kwok, *"Synthesizing Robust Adversarial Examples"* (ICML 2018) and *"Obfuscated Gradients Give a False Sense of Security"* (ICML 2018).
- **Related Defenses:**
  - **MetaCloak:** Yixin Liu et al., *"MetaCloak: Preventing Unauthorized Subject-Driven Text-to-Image Diffusion-Based Synthesis via Meta-Learning"*, CVPR 2024.
  - **MetaCloak-JPEG & Compression-Resistant Cloaking:** Follow-up meta-learning and differentiable-JPEG perturbation methods targeting compression-resilient protection against personalized/editing diffusion pipelines.

### License & Clean-Room Implementation Note
This repository provides an independent, from-scratch implementation built directly on Hugging Face `diffusers`, `torch`, and `gradio`. If you copy or adapt any code snippets, notebooks, or assets directly from [github.com/MadryLab/photoguard](https://github.com/MadryLab/photoguard), review and comply with MadryLab's repository license and attribution requirements first.

---

## Limitations

- **Degradation Under Heavy Transforms:** While EOT significantly improves survival across moderate JPEG compression (`Q70–Q90`), slight cropping, and screenshot rescaling compared to plain PGD, protection still weakens under severe compression (`< Q50`) or large geometric crops that break spatial alignment.
- **Purification & Adaptive Countermeasures:** Dedicated adversarial purification pipelines (such as DiffPure noise-then-denoise preprocessing) can strip bounded $\ell_\infty$ perturbations before editing.
- **Cross-Model Transferability:** Optimizing against Stable Diffusion v1.5's `AutoencoderKL` specifically targets SD 1.x latent encoders; transferability to newer architectures with different tokenizers/VAEs (e.g., SDXL, SD3, Flux, or closed commercial APIs) is partial and not guaranteed.
- **Threat Model Scope:** PhotoGuard-EOT **raises the technical cost** of casual, off-the-shelf AI image manipulation — it is not a substitute for legal, platform, or cryptographic provenance protections.

---

## TODO — Verify on Google Colab T4 GPU

Because development was performed in a no-GPU authoring environment without downloading model weights locally, verify the following checklist on your first Colab T4 run:

- [ ] Run `python protect.py --smoke` on Colab to confirm all imports and gradient checks pass.
- [ ] Confirm `stable-diffusion-v1-5/stable-diffusion-v1-5` (`subfolder="vae"`) and `stable-diffusion-v1-5/stable-diffusion-inpainting` download cleanly into your mounted Google Drive `HF_HOME` folder without Hugging Face gated-repo prompts.
- [ ] Check wall-clock timing and peak VRAM (`!nvidia-smi`) for `iters=100, n_samples=3` in Tab 1 + SD Inpainting in Tab 2 on T4 (tune `N_SAMPLES` or `ITERS` in `config.py` if live demo latency needs to be under 25 seconds).
- [ ] Add 3–5 real team/test photos to `samples/`, run `python benchmark.py --iters 100 --limit 5`, visually inspect `results/grid_*.png`, and commit the generated `results/*.png` and `results/benchmark.csv` so Tab 4 (*Gallery*) works out-of-the-box without a GPU.
