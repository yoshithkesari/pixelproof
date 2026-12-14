# Google Colab Setup Guide — PhotoGuard-EOT

Before running any cells, switch your Colab runtime to a GPU:
**Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save**.

Copy and paste each code block below into its own Google Colab cell.

---

## Cell 1 — Verify NVIDIA T4 GPU
```python
!nvidia-smi

import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.")
```

---

## Cell 2 — Mount Google Drive & Configure Persistent Hugging Face Cache
Storing `HF_HOME` on Google Drive prevents re-downloading ~5 GB of Stable Diffusion v1.5 weights every time a Colab session resets.

```python
import os
from google.colab import drive

drive.mount("/content/drive")

HF_CACHE = "/content/drive/MyDrive/photoguard_eot_hf_cache"
os.makedirs(HF_CACHE, exist_ok=True)
os.environ["HF_HOME"] = HF_CACHE
print("HF_HOME set to:", os.environ["HF_HOME"])
```

---

## Cell 3 — Clone or Pull the Team GitHub Repository
Replace `<YOUR_GITHUB_ORG_OR_USER>/<YOUR_REPO_NAME>` with your team's repository URL.

```python
import os

REPO_URL = "https://github.com/<YOUR_GITHUB_ORG_OR_USER>/<YOUR_REPO_NAME>.git"
REPO_DIR = "/content/Photoguard"

if not os.path.exists(REPO_DIR):
    !git clone {REPO_URL} {REPO_DIR}
else:
    %cd {REPO_DIR}
    !git pull

%cd {REPO_DIR}
!ls -la
```

---

## Cell 4 — Install Python Dependencies
(`torch` and `torchvision` are already preinstalled on Colab and intentionally excluded from `requirements.txt`.)

```python
!pip install -q -r requirements.txt
```

---

## Cell 5 — Run Fast Smoke Test (No Model Download Required)
```python
!python protect.py --smoke
```

---

## Cell 6 — Launch the 4-Tab Gradio Web App
Click the `Running on public URL: https://xxxx.gradio.live` link printed in the output to open the full UI in your browser. (Stop the cell when you want to run CLI benchmarks below.)

```python
!python app.py
```

---

## Cell 7 — Upload Sample Photos & Run Benchmark Suite
Upload 3–5 test portraits or photos into `samples/`, then run `benchmark.py` to generate:
- `results/benchmark.csv`
- `results/benchmark.png`
- `results/grid_1_*.png`, `results/grid_2_*.png`, `results/grid_3_*.png`

```python
from google.colab import files
import shutil, os

os.makedirs("samples", exist_ok=True)
uploaded = files.upload()  # Select 3-5 .jpg or .png photos from your computer
for fname in uploaded.keys():
    shutil.move(fname, os.path.join("samples", fname))

!ls -la samples/
```

```python
# Full benchmark (metrics + bar chart + 3 Stable Diffusion edit comparison grids)
!python benchmark.py --iters 100 --limit 5

# Copy benchmark artifacts to Google Drive so they persist across Colab sessions
!mkdir -p /content/drive/MyDrive/photoguard_eot_results
!cp -r results/*.png results/*.csv /content/drive/MyDrive/photoguard_eot_results/
print("Backed up results/ to Google Drive!")
```

---

## Cell 8 — (Optional) Single-Image CLI Protection
```python
!python protect.py \
    --input samples/example.jpg \
    --output results/example_protected.png \
    --mode eot \
    --iters 100
```
