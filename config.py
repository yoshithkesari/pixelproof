"""Central configuration for PhotoGuard-EOT.

All Hugging Face model identifiers, cache paths, and default attack/evaluation
hyperparameters live here so the team can swap models or tune defaults in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Hugging Face Model IDs (change here to swap base models)
# ---------------------------------------------------------------------------
VAE_MODEL: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
VAE_SUBFOLDER: str = "vae"
INPAINT_MODEL: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"

# Cache directory: reads HF_HOME (point this to Google Drive on Colab)
CACHE_DIR: str = os.environ.get("HF_HOME", "./hf_cache")

# ---------------------------------------------------------------------------
# Default Attack & Preprocessing Hyperparameters
# ---------------------------------------------------------------------------
EPS: float = 0.06       # L-infinity perturbation budget in [0, 1] pixel space (~15/255)
STEP: float = 0.01      # PGD step size per iteration
ITERS: int = 100        # Default PGD optimization iterations
N_SAMPLES: int = 3      # Number of EOT random transform draws averaged per step
MAX_SIDE: int = 512     # Resize longest image side to this (dims rounded to multiples of 8)
SEED: int = 42          # Fixed random seed for reproducibility

# ---------------------------------------------------------------------------
# Evaluation & Demo Defaults
# ---------------------------------------------------------------------------
EVAL_TRANSFORMS: tuple[str, ...] = (
    "none",
    "jpeg90",
    "jpeg75",
    "jpeg50",
    "resize0.5",
    "blur",
    "noise",
    "screenshot_sim",
    "whatsapp_sim",
)

QUICK_ROBUSTNESS_TRANSFORMS: tuple[str, ...] = (
    "none",
    "jpeg75",
    "resize0.5",
    "screenshot_sim",
    "whatsapp_sim",
)

DEFAULT_EDIT_PROMPT: str = (
    "a cyberpunk neon cityscape background with dramatic lighting, photorealistic"
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent
SAMPLES_DIR: Path = PROJECT_ROOT / "samples"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
PROTECTED_CACHE_DIR: Path = RESULTS_DIR / "protected"


def get_device() -> str:
    """Return 'cuda' when an NVIDIA GPU is available, otherwise 'cpu'."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
