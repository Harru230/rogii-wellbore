# License Audit — Code, Libraries & Pretrained Weights (ROGII Rule B.5 / C.6.c)

Winners (Top 8) grant the Competition Sponsor a **Non-Exclusive, perpetual, irrevocable, worldwide, royalty-free commercial license**. All code, libraries, and pretrained model checkpoints MUST carry commercial-friendly OSI-approved open-source licenses (Apache-2.0, MIT, BSD-3-Clause).

## 1. Approved Pretrained Backbones & Checkpoints
Verify exact checkpoint ID before training:
- `resnet34d.ra2_in1k` / `resnet50d.ra2_in1k` (`timm` original Ross Wightman ImageNet-1k weights): **Apache-2.0** (`license: apache-2.0` on HuggingFace Hub `timm/resnet34d.ra2_in1k`, `timm/resnet50d.ra2_in1k`).
- `convnext_tiny.fb_in1k` / `convnext_small.fb_in1k` / `convnext_base.fb_in1k` (Facebook Research ConvNeXt ImageNet-1k weights): **MIT License** (`facebookresearch/ConvNeXt` LICENSE = MIT).
- `swin_base_patch4_window7_224.ms_in1k` (Microsoft Research Swin Transformer ImageNet-1k ONLY weights, `https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth`): **MIT License** (`microsoft/Swin-Transformer` LICENSE = MIT, `bytes=352792251`, `SHA-256: 2c2d9bdc3d45fe589a65486dc8b083a2d01322a30cf59b4821ca50489f66d95c`).
- Torchvision `resnet34` / `resnet50` (`IMAGENET1K_V1` / `V2`): **BSD-3-Clause**.

## 2. Disallowed / Avoided Checkpoints & Libraries
- **DO NOT USE** `*.fb_in22k*` or `*.in22k*` checkpoints where ImageNet-21k/22k weight distribution carries non-commercial academic terms or unclear provenance. Stick strictly to ImageNet-1k (`in1k`) or from-scratch weights.
- **DO NOT USE** GPL / AGPL / CC-BY-NC libraries (e.g. Ultralytics YOLOv8+ AGPL-3.0).

## 3. Core Dependencies
- Python, NumPy, SciPy, scikit-image, pandas: **BSD-3-Clause / PSF**
- PyTorch, torchvision: **BSD-3-Clause**
- OpenCV (`opencv-python-headless`), `timm`: **Apache-2.0**
- `LightGBM`: **MIT**
- `OR-Tools` (`ortools.graph.python.min_cost_flow`): **Apache-2.0**
- `scikit-learn` (`HistGradientBoosting` / metrics): **BSD-3-Clause**
- `segmentation_models_pytorch` (if used): **MIT**
- `tifffile`, `imagecodecs`: **BSD-3-Clause**, `zarr`: **MIT** (windowed LZW TIFF strip reads in `_read_rgb_crop`; Pillow fallback keeps the run correct if they are absent)
