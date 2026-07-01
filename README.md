# Generate Realistic Video

A multimodal deep learning model that generates realistic video frames from four sensor modalities: **RGB**, **Depth**, **Semantic Segmentation**, and **LiDAR** — trained on the [nuScenes](https://www.nuscenes.org/) autonomous driving dataset.

---

## Architecture

```
[RGB]          → RGBEncoder   ──┐
[Depth]        → DepthEncoder ──┤
[Segmentation] → SegEncoder   ──┼──→ CrossAttentionFusion ──→ VideoDecoder ──→ Generated Frame
[LiDAR]        → LiDAREncoder ──┘
```

Each modality is independently encoded into a `hidden_dim`-dimensional feature vector. A **cross-attention fusion** module then combines all four vectors, and a convolutional **decoder** upsamples the fused representation back into a full RGB frame `(3 × 256 × 256)`.

Total parameters: ~5.7 M — small enough to train on a free Colab T4 GPU.

---

## Project Structure

```
generate_realistic_video/
├── src/
│   ├── models/
│   │   ├── encoders.py        # RGBEncoder, DepthEncoder, SegEncoder, LiDAREncoder
│   │   ├── fusion.py          # CrossAttentionFusion, ConcatFusion
│   │   ├── decoder.py         # VideoDecoder (conv upsampling)
│   │   └── multimodal_net.py  # Full MultiModalVideoNet model
│   ├── data/
│   │   ├── nuscenes_loader.py # nuScenes PyTorch Dataset
│   │   └── transforms.py      # Data augmentation & preprocessing
│   ├── training/
│   │   ├── trainer.py         # Training loop
│   │   ├── losses.py          # L1 + perceptual loss
│   │   └── metrics.py         # PSNR, SSIM, FID
│   └── utils/
│       └── visualization.py   # Frame & attention weight visualization
├── notebooks/
│   ├── 01_data_pipeline.ipynb
│   ├── 02_encoders.ipynb
│   ├── 03_fusion.ipynb
│   ├── 04_decoder.ipynb
│   ├── 05_training.ipynb
│   └── 06_evaluation.ipynb
├── configs/
│   └── model_config.yaml      # All hyperparameters
├── requirements.txt
└── setup.sh                   # Colab setup script
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or on Google Colab:

```bash
bash setup.sh
```

### 2. Get the nuScenes dataset

- Register (free) at [nuscenes.org](https://www.nuscenes.org/nuscenes#download) and download the **Mini split** (~4 GB)
- Or use the [Kaggle mirror](https://www.kaggle.com/datasets/sliceonapie/nuscenes) (no registration needed)

### 3. Run the model

```python
import torch
import yaml
from src.models.multimodal_net import build_model_from_config

with open("configs/model_config.yaml") as f:
    config = yaml.safe_load(f)

model = build_model_from_config(config)

# Dummy batch
B = 2
rgb   = torch.randn(B, 3, 256, 256)
depth = torch.randn(B, 1, 256, 256)
seg   = torch.randn(B, 19, 256, 256)
lidar = torch.randn(B, 1000, 4)

out = model(rgb, depth, seg, lidar)
print(out["frame"].shape)        # (2, 3, 256, 256)
print(out["attn_weights"].shape) # (2, 4, 4)
```

### 4. Train

Open and run the notebooks in order (`01` → `06`), or plug the trainer directly:

```python
from src.training.trainer import Trainer

trainer = Trainer(model, config)
trainer.train(train_loader, val_loader)
```

---

## Configuration

All hyperparameters live in [configs/model_config.yaml](configs/model_config.yaml):

| Parameter | Default | Description |
|---|---|---|
| `hidden_dim` | 256 | Feature dimension per encoder |
| `num_heads` | 4 | Attention heads in fusion |
| `batch_size` | 2 | Safe for Colab T4 (15 GB VRAM) |
| `lr` | 1e-4 | Adam learning rate |
| `epochs` | 10 | Training epochs |
| `perceptual_weight` | 0.1 | Perceptual vs L1 loss weight |

---

## Requirements

- Python 3.8+
- PyTorch 2.1+
- CUDA GPU recommended (works on Colab T4)

See [requirements.txt](requirements.txt) for the full list.
