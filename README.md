# HF-Font

**HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion**

PyTorch research implementation for few-shot Chinese font generation. This repository contains the archived research code prepared for an arXiv preprint. The preprint link and citation will be added after publication.

## Overview

HF-Font uses a gated spatial reference encoder and a Laplacian-based high-frequency encoder. Spatial component cross-attention and high-frequency fusion combine reference style with content representations. The generator also integrates similarity-guided global style before decoding the target glyph.

## Repository layout

```text
build_dataset/       LMDB and metadata preparation
cfgs/                Original experiment configurations (portable paths)
datasets/            Glyph rendering and dataset loaders
meta/                Character split lists
model/               Generator, encoders, fusion blocks and discriminator
trainer/             Training and loss functions
utils/               Logging and visualization
pretrained_weights/  Asset placement instructions and checksums
train.py             Training entry point
inference.py         Inference entry point
VQ-VAE.py            Legacy VQ-VAE analysis script
```

## Environment

Run commands from the repository root on a CUDA-enabled Linux system. The original archive contains Python 3.8 bytecode, but exact dependency versions were not supplied. A CUDA-compatible PyTorch/torchvision installation is required; select matching builds using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency list is an import inventory, not a verified lockfile. CPU-only inference is not supported by the archived implementation.

## Assets

Extract the separately distributed `HF-Font_assets.zip` into the repository root. It contains the original VQ-VAE files and character-similarity JSON. Verify their integrity with:

```bash
(cd pretrained_weights && sha256sum -c SHA256SUMS)
```

The similarity JSON is approximately 366 MB and must not be committed directly to GitHub. Use a release asset or another authorized hosting service. The original archive does **not** contain a trained HF-Font generator checkpoint; inference requires one from training or a separately supplied release. Only load trusted PyTorch checkpoints.

## Data preparation

Prepare grayscale 128 × 128 glyph images, named with the literal character (e.g. `永.png`). Place fonts in the following layout:

```text
data/FontDirectory/
  content/kaititrain_FFG/永.png
  train/font_A/永.png
  val/font_B/永.png
```

Each font directory should contain the appropriate character inventory. The `meta/` folder contains the original seen, unseen and combined Unicode lists. Obtain font files independently with appropriate usage permissions. The archive does not include the rendered dataset or the original font files.

```bash
bash build_dataset/build_trainset.sh
```

This creates `data/FFG3500/lmdb/` and metadata including `data/FFG3500/meta/train.json`. **Warning:** the dataset builder deletes an existing LMDB at that destination. Use a dedicated output directory. Adjust configuration paths and the content font name to match your own data if necessary.

## Training

```bash
bash train.sh hf_font
# Or resume from a trusted checkpoint:
python train.py hf_font cfgs/custom.yaml --resume path/to/checkpoint.pth
```

The original numerical configuration values are retained. The default custom configuration specifies four reference glyphs, 128 × 128 images, eight attention heads and 100 VQ codebook entries. The implementation of global style aggregation explicitly expects four references. Do not change `kshot` without adapting and validating the corresponding code.

## Inference

Prepare a content glyph directory and a reference glyph directory containing at least four style glyphs. The content directory must cover the target characters in `cfg.all_content_json`.

```bash
bash inference.sh path/to/hf_font.pth \
  data/FontDirectory/content/kaititrain_FFG \
  data/references/style1 outputs/inference
```

Generated images are written under the style-named output directory in `images/`. The inference script rebuilds its temporary LMDB; use a dedicated output directory. The VQ-VAE parameter file and similarity JSON are required in addition to the generator checkpoint.

## Acknowledgments and licensing

The implementation builds on [VQ-Font (ICCV 2023)](https://github.com/awei669/VQ-Font), *Few Shot Font Generation via Transferring Similarity Guided Global Style and Quantization Local Style*. Its upstream MIT notice is included in `LICENSE-VQ-Font`. The license for the HF-Font modifications and redistribution rights for the assets should be confirmed by the authors before public release. No new project-wide license is assigned by this preparation pass.

## Citation

Please cite the HF-Font preprint once its arXiv record is available, and acknowledge VQ-Font where relevant.
