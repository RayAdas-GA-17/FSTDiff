# FSTDiff: One-Shot Font Generation via Cross-Font Style Transformation Learning

This repository is the official implementation of **"FSTDiff: One-Shot Font Generation via Cross-Font Style Transformation Learning"**, built upon the [FontDiffuser](https://github.com/yeungchenwa/FontDiffuser) framework with the addition of a **cross-font style transformation feature** for improved style transfer.

## Overview

FSTDiff addresses the one-shot font generation task — generating a complete font set from a single reference character image. The key contribution is a **Style Transformation Encoder (FSTE)** that explicitly learns the style transformation between a content font and a reference style font, enabling more accurate style transfer while preserving content structure.

### Architecture

FSTDiff consists of four core components:

- **Content Encoder** — Encodes content images and extracts multi-scale content features.
- **Style Encoder** — Encodes style images and extracts multi-scale style features.
- **Style Transformation Encoder (FSTE)** — The core contribution. Takes paired content and style features, computes cross-attention between learnable latent tokens and feature maps from both domains, and produces a **style transformation feature** representing the difference vector from content font to target style font. Supports Gaussian-distribution-based stochastic sampling for diversity.
- **UNet with MCA/StyleRSI Blocks** — A diffusion UNet modified with Multi-Content Attention (MCA) down blocks and StyleRSI up blocks, conditioning on the style transformation features, content features, and reference style features.

### Sampling

Uses **DPM-Solver++** for fast and high-quality sampling (default 20 steps).

## Dataset Preparation

1. Organize your font images under `data_root` with the structure:
   ```
   ├── image/
   │   ├── content/       # Content font images
   │   ├── train/         # Training font images
   │   └── val/           # Validation font images
   ├── meta/              # train/val splits JSON
   └── ttf/               # TTF files (for rendering)
   ```
2. Use scripts in `build_dataset/` to generate metadata.

## Sampling

```bash
python sample.py --output_dir /path/to/output --guidance_scale 7.5
```

## Web Demo

```bash
python gradio_app.py
```

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@inproceedings{li2025fstdiff,
  title={FSTDiff: One-Shot Font Generation via Cross-Font Style Transformation Learning},
  author={Li, Shilin and Zhu, Anna},
  booktitle={International Conference on Document Analysis and Recognition (ICDAR)},
  pages={167--182},
  year={2025},
  publisher={Springer}
}
```

## Acknowledgments

This repository is based on [FontDiffuser](https://github.com/yeungchenwa/FontDiffuser). We thank the authors for their open-source contribution.
