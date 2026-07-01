#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Colab Setup Script — Module 1: Multimodal Model Architecture
# Run this in a Colab cell:  !bash setup.sh
# ─────────────────────────────────────────────────────────────────────────────

echo "=== Installing dependencies ==="
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -q nuscenes-devkit open3d torchmetrics matplotlib pyyaml tqdm scikit-image

echo ""
echo "=== nuScenes Mini Dataset ==="
echo "To download the nuScenes mini dataset (free, requires registration):"
echo ""
echo "  1. Go to: https://www.nuscenes.org/nuscenes#download"
echo "  2. Create a free account and accept the terms"
echo "  3. Download: 'Mini split' (~4 GB)"
echo "  4. Upload to your Google Drive and mount it:"
echo ""
echo "     from google.colab import drive"
echo "     drive.mount('/content/drive')"
echo "     NUSCENES_DATAROOT = '/content/drive/MyDrive/nuscenes'"
echo ""
echo "  OR: Use the Kaggle nuScenes dataset (no registration needed):"
echo "     !pip install kaggle"
echo "     # Download from: https://www.kaggle.com/datasets/sliceonapie/nuscenes"
echo ""
echo "=== Setup complete! ==="
echo "GPU available: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU name:      $(python3 -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU only\")')"
