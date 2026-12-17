# Denoising to Drifting

Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models

Training and inference for NCCT-to-T2 translation with a shared UNet. 
Four trainers:
- `train_diffusion.py` — DDIM diffusion
- `train_cfm.py` — conditional flow matching
- `train_drift_pixels.py` — generative drifting with pixel features
- `train_drift_features.py` — generative drifting with a ResNet18 or DenseNet121 feature encoder

`extract_metrics.py` scores saved test images. 
`model_metrics_comparisons.py` averages those CSVs and writes a LaTeX table.

## Data

Images are 8-bit PNGs. `manifest.json` lists filenames per split:

```json
{
  "files": {
    "train": ["case001.png"],
    "validation": ["case002.png"],
    "test": ["case003.png"]
  }
}
```

Layout expected by the trainers (`DATA_ROOT = "../Datasets/LSpine"`):

```
Datasets/LSpine/
  manifest.json
  NCCT/
  T2/
```

Each filename in the manifest must exist in both folders. Channel `SELECT_CHANNEL` (default 2) is read and scaled to `[0, 1]`.

## Setup

Python packages used by the scripts: `torch`, `torchvision`, `monai`, MONAI Generative (`generative`), `opencv-python`, `numpy`, `kornia`, `tqdm`, `termcolor`, `pandas`, `torchmetrics`, `pyiqa`.

DenseNet drifting also needs a RadImageNet checkpoint at `./encoder_models/DenseNet121.pt`.

## Run

Edit the constants at the top of a trainer, then run it from this directory:

```bash
python train_cfm.py
```

`MODE` is one of `train`, `test`, `both`, `test_multiple`, `train_test_multiple`. `test` and `test_multiple` load `outputs/<experiment>/checkpoints/last.pt`. Outputs go to `outputs/<EXPERIMENT_NAME>/` (`checkpoints`, `viz`, `determinism`, `inference`).

Metrics read ground-truth T2 from `./Datasets/LSpine/` and predictions from `./outputs/Denoising2Drifting/<experiment>/inference/<MODE>/`. Set `SOURCE_DIR`, `OUTPUT_DIR`, and `MODEL_COMPS` in `extract_metrics.py`, then:

```bash
python extract_metrics.py
python model_metrics_comparisons.py
```
