---
title: 'Module 1 — Multimodal Model Architecture and Training Loop (Learning Project)'
type: 'feature'
created: '2026-05-23'
status: 'in-review'
baseline_commit: 'NO_VCS'
context: []
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Problem:** Vinay is a PyTorch beginner who wants to learn how to build, design, and train multimodal AI models by doing — using a real task: generating realistic video from LiDAR, depth maps, segmentation, and RGB video data.

**Approach:** Build six concept-first Jupyter notebooks (one concept per notebook) that teach multimodal model construction from scratch on Google Colab T4, using nuScenes mini as the dataset. Each notebook starts with a plain-English explanation of the concept before writing any code. Modules 2–5 (fine-tuning, RLHF, LLM-as-judge, optimization) are deferred to later specs.

## Boundaries & Constraints

**Always:**
- Beginner-first: every notebook opens with a "What and Why" section in plain English before any code
- All tools free and open-source: PyTorch, nuScenes-devkit, open3d, torchvision — no paid APIs
- Colab T4 compatible (≤15 GB VRAM); use `torch.cuda.empty_cache()` between heavy steps
- Each notebook must be runnable independently (self-contained imports and data checks)
- Code comments explain the WHY, not just the what — this is a teaching artifact

**Ask First:**
- If nuScenes mini download fails — ask user for alternative data source before switching
- If a concept has multiple valid implementations (e.g. early vs late fusion) — present the trade-off, ask which to implement first
- If VRAM exceeds 12 GB during training notebook — ask user before reducing batch size

**Never:**
- No pre-trained model downloads heavier than 500 MB (keep Colab sessions fast)
- No black-box wrappers (e.g. nerfstudio CLI) in the model notebooks — build from PyTorch primitives so the internals are visible and learnable
- No skipping the "What and Why" section to save time — it is the primary learning artifact
- Fine-tuning, RLHF, LLM-as-judge, and optimization are out of scope for this spec

## I/O & Edge-Case Matrix

| Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----------|--------------|---------------------------|----------------|
| Happy path | nuScenes mini scene, Colab T4 | All 6 notebooks run top-to-bottom; training notebook produces a loss curve and sample output frame | N/A |
| nuScenes not downloaded | Missing dataroot | Clear error cell at top of each notebook: "Run Setup cell first" with the download command | Raise `FileNotFoundError` with fix instructions |
| CUDA unavailable | CPU-only runtime | Notebooks detect `device` automatically; warn user that training will be slow; suggest switching runtime | `device = "cuda" if torch.cuda.is_available() else "cpu"` with printed warning |
| Encoder input shape mismatch | Wrong tensor dimensions passed to model | `assert` with human-readable message: expected shape, got shape, fix hint | `AssertionError` with shape debug info |

</frozen-after-approval>

## Code Map

- `notebooks/01_data_pipeline.ipynb` -- Concept: what is data preprocessing; loads nuScenes mini, extracts all 4 modalities, visualizes each with matplotlib
- `notebooks/02_encoders.ipynb` -- Concept: what is an encoder; builds RGB CNN encoder, depth encoder, segmentation encoder, LiDAR PointNet-lite; shows output feature shapes
- `notebooks/03_fusion.ipynb` -- Concept: what is multimodal fusion; implements concatenation fusion then cross-attention fusion; visualizes attention weights
- `notebooks/04_decoder.ipynb` -- Concept: what is a decoder; builds a convolutional upsampling decoder that generates video frames from fused features
- `notebooks/05_training.ipynb` -- Concept: what is a training loop; wires full model, implements L1+perceptual loss, Adam optimizer, trains 10 epochs on mini scene, plots loss curve
- `notebooks/06_evaluation.ipynb` -- Concept: what are evaluation metrics; computes SSIM and PSNR on held-out frames, generates a short video from model output
- `src/data/nuscenes_loader.py` -- `load_scene(dataroot, scene_token) -> dict` with RGB frames, LiDAR arrays, depth maps, segmentation masks and camera poses
- `src/data/transforms.py` -- `preprocess_frame(rgb, depth, seg, lidar)` — resize to 256×256, normalize, convert LiDAR to voxel grid
- `src/models/encoders.py` -- `RGBEncoder`, `DepthEncoder`, `SegEncoder`, `LiDAREncoder` — each a small CNN/MLP, output 256-dim feature vector
- `src/models/fusion.py` -- `CrossAttentionFusion(modalities: list[Tensor]) -> Tensor` — multi-head cross-attention across modality features
- `src/models/decoder.py` -- `VideoDecoder(fused_features) -> frame_tensor` — 4-layer transposed convolution upsampler to 256×256 RGB
- `src/models/multimodal_net.py` -- `MultiModalVideoNet` — composes all encoders + fusion + decoder into one `nn.Module`
- `src/training/losses.py` -- `reconstruction_loss(pred, target)` (L1) + `perceptual_loss(pred, target)` (VGG features via torchvision)
- `src/training/trainer.py` -- `Trainer.train(model, dataloader, epochs)` — training loop with loss logging and checkpoint saving
- `src/training/metrics.py` -- `compute_ssim(pred, target)`, `compute_psnr(pred, target)` using `torchmetrics`
- `src/utils/visualization.py` -- `show_modalities(frame_dict)`, `plot_loss_curve(losses)`, `save_video(frames, path)`
- `configs/model_config.yaml` -- all hyperparameters: `hidden_dim: 256`, `num_heads: 4`, `batch_size: 2`, `lr: 1e-4`, `epochs: 10`
- `requirements.txt` -- pinned: `torch>=2.1`, `torchvision>=0.16`, `nuscenes-devkit>=1.3`, `open3d>=0.18`, `torchmetrics>=1.2`, `matplotlib`, `pyyaml`
- `setup.sh` -- one-cell Colab setup: pip install all deps + nuScenes mini download instructions

## Tasks & Acceptance

**Execution:**
- [x] `requirements.txt` + `setup.sh` -- Pin all dependencies; add nuScenes mini download instructions -- foundation for all notebooks
- [x] `src/data/nuscenes_loader.py` -- Implement `load_scene`; return dict with all 4 modalities aligned by frame timestamp -- used by all notebooks
- [x] `src/data/transforms.py` -- Implement `preprocess_frame`; resize + normalize + LiDAR voxelization -- standardizes inputs across modalities
- [x] `src/models/encoders.py` -- Implement all 4 encoders as `nn.Module` with matching output dim (256) -- each notebook 02 section tests one encoder
- [x] `src/models/fusion.py` -- Implement `CrossAttentionFusion` with `nn.MultiheadAttention`; include concatenation fallback -- notebook 03 compares both
- [x] `src/models/decoder.py` -- Implement `VideoDecoder` with 4 `nn.ConvTranspose2d` layers up to 256×256 -- notebook 04 visualizes each upsampling step
- [x] `src/models/multimodal_net.py` -- Compose full `MultiModalVideoNet`; verify end-to-end forward pass with dummy tensors -- used in notebooks 05 and 06
- [x] `src/training/losses.py` -- Implement L1 reconstruction loss + VGG perceptual loss -- notebook 05 explains why each loss matters
- [x] `src/training/trainer.py` -- Implement training loop with per-epoch loss logging and checkpoint saving every 5 epochs -- notebook 05 core
- [x] `src/training/metrics.py` -- Implement SSIM and PSNR via torchmetrics -- notebook 06 computes on held-out frames
- [x] `src/utils/visualization.py` -- Implement modality visualizer, loss plotter, video saver -- used throughout all notebooks
- [x] `notebooks/01_data_pipeline.ipynb` -- "What and Why" + load scene + visualize all 4 modalities side-by-side -- first learnable deliverable
- [x] `notebooks/02_encoders.ipynb` -- "What and Why" + build and test each encoder + show output shapes -- teaches feature extraction
- [x] `notebooks/03_fusion.ipynb` -- "What and Why" + concatenation vs cross-attention + visualize attention -- teaches fusion strategies
- [x] `notebooks/04_decoder.ipynb` -- "What and Why" + build decoder + show each upsampling step -- teaches generation
- [x] `notebooks/05_training.ipynb` -- "What and Why" + full training loop + loss curve plot -- teaches model optimization basics
- [x] `notebooks/06_evaluation.ipynb` -- "What and Why" + SSIM/PSNR on test frames + save output video -- closes the learning loop

**Acceptance Criteria:**
- Given a fresh Colab T4 runtime, when setup.sh is run then all notebooks execute top-to-bottom without errors
- Given notebook 02, when an encoder is called with a correctly shaped input, then it returns a (batch, 256) feature tensor and the shape is printed to confirm
- Given notebook 03, when `CrossAttentionFusion` runs, then attention weights are visualized as a heatmap showing which modalities attended to which
- Given notebook 05, when training runs for 10 epochs, then a loss curve is displayed and loss decreases from epoch 1 to epoch 10
- Given notebook 06, when evaluation runs on held-out frames, then SSIM and PSNR values are printed and at least one generated frame is saved to disk

## Design Notes

**Why cross-attention for fusion?** Concatenation is simpler to understand but treats all modalities equally. Cross-attention lets the model learn which modality to trust more for each spatial region (e.g., trust depth more in low-texture areas). Notebook 03 implements both so the learner can compare the attention heatmap vs the dumb concatenation result.

**PointNet-lite for LiDAR:** Full PointNet is overkill for learning. Use a simple 3-layer MLP on (x, y, z, intensity) point features followed by global max-pooling. Same principle, much easier to trace and understand.

**Perceptual loss:** VGG features are preloaded from torchvision (no extra download). Freeze VGG weights — it is not being trained, just used as a fixed feature extractor to measure "perceptual similarity" vs raw pixel L1.

## Verification

**Commands:**
- `python -c "import torch, torchvision, nuscenes, open3d, torchmetrics; print('all imports OK')"` -- expected: prints "all imports OK"
- `python -c "from src.models.multimodal_net import MultiModalVideoNet; import torch; m = MultiModalVideoNet(); out = m(torch.randn(1,3,256,256), torch.randn(1,1,256,256), torch.randn(1,19,256,256), torch.randn(1,1000,4)); print(out.shape)"` -- expected: `torch.Size([1, 3, 256, 256])`

**Manual checks:**
- Open notebook 01 in Colab — confirm all 4 modalities visualize correctly (RGB image, depth heatmap, segmentation color map, LiDAR scatter plot)
- Open notebook 05 — confirm loss curve shows downward trend over 10 epochs
- Open notebook 06 — confirm a generated video frame is saved and visually resembles the input scene
