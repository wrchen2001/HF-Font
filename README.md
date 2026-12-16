# HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion

[![arXiv](https://img.shields.io/badge/arXiv-2612.23702-b31b1b.svg)](https://arxiv.org/abs/2612.23702)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)

Official PyTorch implementation of **HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion**.

**Weiran Chen, Guiqian Zhu, Ying Li, Yi Ji, and Chunping Liu**

[[Paper]](https://arxiv.org/abs/2612.23702) 


## Abstract

Few-shot font generation aims to create new fonts with a limited number of glyph references. It can be used to greatly reduce the workload of manual font design. However, although existing methods have achieved satisfactory performance, they still struggle to capture delicate glyph details, thus resulting in stroke errors, artifacts, and blurriness. To address these problems, we propose HF-Font, a novel framework that generates fonts with higher structural fidelity. Specifically, inspired by the observation that high-frequency information of character images often contains distinct style patterns (\textit{e.g.}, glyph topology and stroke variation), we develop a novel style-enhanced module to improve the style extraction by incorporating high-frequency features from reference images using a high-pass filter. Then, for guiding the generation process, we design a Style-Content Fusion Module (SCFM), which integrates the style features with a component-wise codebook that encodes content semantics. Moreover, we also introduce a style contrastive loss to better transfer high-frequency features. Extensive experiments show that our HF-Font outperforms the state-of-the-art methods in both qualitative and quantitative evaluations, demonstrating its effectiveness across diverse font styles and characters.


## Framework

<div align="center">
  <img src="Paper_IMG/Framework.png" width="100%" alt="Overview of HF-Font">
  <p><em>Overview of the proposed HF-Font framework.</em></p>
</div>

As described in the paper, HF-Font introduces three main designs:

- **Style-Enhanced Module:** Parallel spatial and high-frequency style encoders extract complementary style representations. A Laplacian high-pass filter highlights local glyph details, while a gating mechanism suppresses non-informative spatial feature responses.
- **Style-Content Fusion Module (SCFM):** Two Grouped Residual Attention Blocks (GRABs), incorporating the Grouped Residual Layer (GRL) and Exponential-Space Relative Position Bias (ES-RPB), integrate style representations with a component-wise content codebook.
- **Style Contrastive Loss:** The proposed objective encourages high-frequency features of glyphs from the same font to be close while separating features from different fonts.

## Installation

HF-Font requires a CUDA-enabled Linux environment. Python 3.8 was used in the original implementation. The exact PyTorch, torchvision, and CUDA versions used in the reported experiments have not been verified.

Clone the repository and create a Python environment:

```bash
git clone https://github.com/wrchen2001/HF-Font.git
cd HF-Font
conda create -n hffont python=3.8
conda activate hffont
```

Install CUDA-compatible versions of PyTorch and torchvision following the [official installation guide](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

**Note:** CPU-only inference is not supported. The dependency list is not a verified environment lockfile. See [RELEASE_REVIEW.md](RELEASE_REVIEW.md) for reproducibility details.

## Data Preparation

### 1. Prepare Font Images

1. Collect font files in `.ttf` (TrueType Font) or `.otf` (OpenType Font) format and organize them into content, training, and validation font groups. Use fonts for which you have the appropriate permissions. The content font used in our experiments is Kai (楷体).
2. Select the characters used for training and testing. In the paper, the dataset contains 575 fonts and 3,500 commonly used Chinese characters per font, rendered at a resolution of 128 × 128 pixels. The experimental splits are summarized below.

| Dataset | Fonts | Characters per font | Description |
| :--- | ---: | ---: | :--- |
| SFSC | 550 | 3,000 | Seen fonts, seen characters (training) |
| UFUC | 24 | 500 | Unseen fonts, unseen characters (testing) |
| SFUC | 550 | 500 | Seen fonts, unseen characters (testing) |
| UFSC | 24 | 3,000 | Unseen fonts, seen characters (testing) |

The content font is used separately from the training and test font groups. The original rendered dataset and font files are not included in this repository.

3. Place the font files in `data/Fonts/` and use `datasets/font2image.py` to render the glyph images. Adjust the input/output paths and character list in the script if necessary, and organize the rendered images into the following structure:

```bash
python datasets/font2image.py
```

```text
data/FontDirectory/
|-- content/
|   `-- kaititrain_FFG/
|       |-- 永.png
|       |-- 字.png
|       `-- ...
|-- train/
|   |-- train_font1/
|   |   |-- 永.png
|   |   `-- ...
|   `-- train_font2/
|       `-- ...
`-- val/
    |-- val_font1/
    |   |-- 永.png
    |   `-- ...
    `-- val_font2/
        `-- ...
```

Each glyph image should be named using the corresponding literal character (e.g., `永.png`). Ensure that each font directory contains the characters required by the corresponding split.

### 2. Prepare Character Lists and Build the LMDB Dataset

Split the character set into training and validation sets, with each character represented by its uppercase Unicode hexadecimal value (e.g., `永` → `6C38`). The conversion can be performed using `hex(ord(ch))[2:].upper()`.

The character lists are provided in `meta/`:

- `train_unis.json`: seen characters.
- `val_unis.json`: unseen characters.
- `train_val_all_characters.json`: combined character set.

Run the following command from the repository root to construct the LMDB dataset and corresponding metadata:

```bash
python -m build_dataset.build_meta4train \
  --saving_dir data/FFG3500 \
  --content_font data/FontDirectory/content/kaititrain_FFG \
  --train_font_dir data/FontDirectory/train \
  --val_font_dir data/FontDirectory/val \
  --seen_unis_file meta/train_unis.json \
  --unseen_unis_file meta/val_unis.json
```

Alternatively, use the provided script:

```bash
bash build_dataset/build_trainset.sh
```

The output includes `data/FFG3500/lmdb/` and `data/FFG3500/meta/train.json`.

**Note:** The dataset builder replaces the existing LMDB at the specified output path. Use a dedicated output directory.

## Pretrained Models

HF-Font requires a pretrained VQ-VAE parameter file and a character-similarity dictionary for both training and inference. Inference additionally requires a trained HF-Font generator checkpoint.

| Asset | Expected file or location | Download |
| :--- | :--- | :--- |
| VQ-VAE parameters | `pretrained_weights/VQ-VAE_Parms_chn_.pth` | TBA |
| Character similarity dictionary | `pretrained_weights/all_char_similarity_unicode.json` | TBA |
| HF-Font generator checkpoint | Path specified by `--weight` | TBA |

<!-- TODO: Add authorized download links for the assets and trained checkpoint. -->

Place the original VQ-VAE and similarity assets in `pretrained_weights/`. If using the separately packaged original assets, extract `HF-Font_assets.zip` into the repository root and verify the provided checksums:

```bash
(cd pretrained_weights && sha256sum -c SHA256SUMS)
```

The trained HF-Font generator checkpoint is not included in the current source archive. Only load trusted checkpoints.

## Training

The overall training process described in the paper consists of two stages:

1. Pre-training the content encoder and component-wise codebook based on [VQ-VAE](https://arxiv.org/abs/1711.00937).
2. Training the few-shot font generation framework using adversarial learning.

### Stage 1: Pre-train the Content Encoder and Codebook

The glyph feature decomposition network is trained to reconstruct 3,000 Chinese characters rendered in the content font. The paper uses an embedding dimension of 256 and a codebook size of 100. After pre-training, the content encoder and codebook are frozen during the main training stage.

The pretrained content encoder is also used to compute character similarity scores for content alignment. The similarity information is stored in a Unicode-indexed dictionary, for example:

```json
{
  "4E07": {"4E01": 0.2143, "4E03": 0.2374},
  "4E08": {"4E01": 0.1137, "4E03": 0.1020}
}
```

The values above are illustrative only. `VQ-VAE.py` contains legacy analysis code, not a validated standalone VQ-VAE training pipeline. Use the original pretrained assets for the current release.

<!-- TODO: Add validated VQ-VAE pretraining and similarity computation commands if the original scripts are recovered. -->

### Stage 2: Train HF-Font

Adjust the configuration file `cfgs/custom.yaml` according to your data and environment.

Some key configuration options are:

| Option | Description |
| :--- | :--- |
| `work_dir` | Output workspace for training results |
| `data_path` | Path to the LMDB dataset |
| `data_meta` | Path to the training metadata JSON file |
| `content_font` | Name of the source content font |
| `all_content_json` | JSON file containing the combined character set |
| `vae_pth` | Path to the pretrained VQ-VAE parameters |
| `sim_path` | Path to the character-similarity JSON file |
| `num_embeddings` | Codebook size (100) |
| `input_size` | Glyph image resolution (128) |
| `kshot` | Number of reference glyphs (4) |
| `batch_size` | Training batch size (8) |
| `g_lr` | Generator learning rate (2e-4) |
| `d_lr` | Discriminator learning rate (4e-4) |
| `iter` | Number of training iterations (600,000) |

Launch training:

```bash
python train.py hf_font cfgs/custom.yaml
```

Alternatively:

```bash
bash train.sh hf_font
```

To resume training from a checkpoint:

```bash
python train.py hf_font cfgs/custom.yaml --resume path/to/checkpoint.pth
```

**Note:** The current global style aggregation implementation expects four reference glyphs. Changing `kshot` alone does not enable arbitrary-shot generation. The archived configuration has not been verified against the exact configuration used for the paper; see [Release Review](RELEASE_REVIEW.md) for known implementation and reproducibility notes.

## Inference

Prepare a directory of content glyph images and a directory containing at least four reference glyphs from the target font. The content directory must cover the target characters specified in `all_content_json`. Ensure that the VQ-VAE parameters and character-similarity dictionary are available before inference.

Run the following command:

```bash
python inference.py cfgs/custom.yaml \
  --weight path/to/hf_font.pth \
  --content_font path/to/content_imgs \
  --img_path path/to/reference_imgs \
  --saving_root outputs/inference
```

Alternatively, use the provided script:

```bash
bash inference.sh path/to/hf_font.pth \
  path/to/content_imgs \
  path/to/reference_imgs \
  outputs/inference
```

The generated glyphs are saved in the `images/` subdirectory of the style-specific output directory. The inference script rebuilds a temporary LMDB, so use a dedicated output directory.


## Acknowledgements

Our implementation builds upon [VQ-Font](https://github.com/awei669/VQ-Font). We sincerely thank the authors for making their code publicly available. The original upstream copyright and MIT license notice are retained in [LICENSE](LICENSE).

<!-- TODO: Confirm the licensing terms for HF-Font modifications and redistributed assets. -->

## Citation

If you find our work useful in your research, please consider citing our paper.

```bibtex
@article{chen2026hffont,
  title   = {HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion},
  author  = {Chen, Weiran and Zhu, Guiqian and Li, Ying and Ji, Yi and Liu, Chunping},
  journal = {arXiv preprint arXiv:2612.23702},
  year    = {2026}
}
```

## Contact

If you have any questions, please feel free to open an [issue](https://github.com/wrchen2001/HF-Font/issues) or contact **wrchen2023@outlook.com**.
