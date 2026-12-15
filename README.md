# HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion

Official PyTorch implementation of **"HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion"** by Weiran Chen and <!-- TODO: add the remaining authors in the final arXiv author order --> [Co-authors].

Paper: arXiv preprint (link to be added).
<!-- TODO: Replace the line above with: Paper can be found at [arXiv](https://arxiv.org/abs/ARXIV_ID). -->

## Abstract

Few-shot font generation aims to create new fonts with a limited number of glyph references, greatly reducing the workload of manual font design. However, existing methods still struggle to capture fine-grained glyph details, resulting in stroke errors, artifacts, and blurriness. To address these problems, we propose HF-Font, a framework that generates fonts with higher structural fidelity. Inspired by the observation that high-frequency information highlights distinctive style patterns, such as glyph topology and stroke variation, we introduce a style-enhanced module that incorporates high-frequency features extracted from reference images using a high-pass filter. We further design a Style-Content Fusion Module (SCFM) to integrate spatial and high-frequency style features with a component-wise codebook encoding content semantics. A style contrastive loss is introduced to facilitate high-frequency style learning. Experimental results reported in our paper demonstrate the effectiveness of HF-Font across diverse font styles and characters.

<div align="center">
  <img src="Paper_IMG/High_frequency.png" width="85%" alt="Glyphs and their high-frequency components">
  <p><em>Character samples and their corresponding high-frequency components.</em></p>
</div>

## Framework

<div align="center">
  <img src="Paper_IMG/Framework.png" width="100%" alt="Overview of HF-Font">
  <p><em>Overview of the proposed HF-Font framework.</em></p>
</div>

As described in the paper, HF-Font introduces three main designs:

- **Style-Enhanced Module:** Parallel spatial and high-frequency style encoders extract complementary style representations. A Laplacian high-pass filter highlights local glyph details, while a gate mechanism suppresses non-informative spatial feature responses.
- **Style-Content Fusion Module (SCFM):** Two Grouped Residual Attention Blocks (GRABs), incorporating the Grouped Residual Layer (GRL) and Exponential-Space Relative Position Bias (ES-RPB), integrate style representations with a component-wise content codebook.
- **Style Contrastive Loss:** The proposed objective encourages high-frequency features of glyphs from the same font to be close while separating features from different fonts.

## Dependencies

The archived implementation is intended for a CUDA-enabled Linux environment. Python 3.8 was used in the original code archive; the exact dependency and CUDA versions for the reported experiments remain to be confirmed.

Install a compatible version of PyTorch and torchvision following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), and then install the remaining dependencies:

```bash
git clone https://github.com/wrchen2001/HF-Font.git
cd HF-Font
pip install -r requirements.txt
```

The dependency inventory includes `sconf`, `PyYAML`, `numpy`, `Pillow`, `scipy`, `opencv-python`, `lmdb`, `einops`, `tqdm`, `fonttools`, `matplotlib`, `pandas`, `pygame`, and `tensorboard`. The requirements file is not a verified environment lockfile. CPU-only inference is not supported by the current implementation.

<!-- TODO: Add the exact tested Python, PyTorch, torchvision, and CUDA versions. -->

## Data Preparation

### Images and Characters

1. Collect font files in `.ttf` (TrueType Font) or `.otf` (OpenType Font) format and organize them into content, training, and validation font groups. Use fonts for which you have the appropriate permissions. The content font used in our experiments is Kai (楷体).
2. Select the characters used for training and testing. In the paper, the dataset contains 575 fonts and 3,500 commonly used Chinese characters per font, rendered at a resolution of 128 × 128 pixels. The experimental splits are summarized below.

| Dataset | Fonts | Characters per font | Description |
| :--- | ---: | ---: | :--- |
| SFSC | 550 | 3,000 | Seen fonts, seen characters (training) |
| UFUC | 24 | 500 | Unseen fonts, unseen characters (testing) |
| SFUC | 550 | 500 | Seen fonts, unseen characters (testing) |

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

### Construct Meta Files and LMDB Environment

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

## Pretrained Weights and Other Assets

HF-Font requires a pretrained VQ-VAE parameter file and a character-similarity dictionary for both training and inference. Inference additionally requires a trained HF-Font generator checkpoint.

| Asset | Expected file or location | Download |
| :--- | :--- | :--- |
| VQ-VAE parameters | `pretrained_weights/VQ-VAE_Parms_chn_.pth` | To be added |
| Character similarity dictionary | `pretrained_weights/all_char_similarity_unicode.json` | To be added |
| HF-Font generator checkpoint | Path specified by `--weight` | To be added |

<!-- TODO: Add authorized download links for the assets and trained checkpoint. -->

Place the original VQ-VAE and similarity assets in `pretrained_weights/`. If using the separately packaged original assets, extract `HF-Font_assets.zip` into the repository root and verify the provided checksums:

```bash
(cd pretrained_weights && sha256sum -c SHA256SUMS)
```

The trained HF-Font generator checkpoint is not included in the current source archive. Only load trusted checkpoints.

## Training Workflow

The overall training process described in the paper consists of two stages:

1. Pre-training the content encoder and component-wise codebook based on [VQ-VAE](https://arxiv.org/abs/1711.00937).
2. Training the few-shot font generation framework using adversarial learning.

### Pre-train the VQ-VAE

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

### Train HF-Font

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

## Infer HF-Font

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

## Experimental Results

### Quantitative Results

The following results are reported in the paper for four-reference font generation.

| Dataset | SSIM ↑ | RMSE ↓ | LPIPS ↓ | FID ↓ | L1 ↓ | User Study ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| UFUC | 0.7518 | 0.2692 | 0.1544 | 50.0632 | 0.0817 | 16.70% |
| SFUC | 0.7335 | 0.2941 | 0.1677 | 46.1692 | 0.1063 | 17.40% |

These are paper-reported results rather than measurements independently reproduced from the current repository.

### Qualitative Results

<div align="center">
  <img src="Paper_IMG/Comparison.png" width="100%" alt="Qualitative comparison on UFUC and SFUC">
  <p><em>Qualitative comparisons on UFUC and SFUC. Blue boxes indicate stroke errors, and red boxes indicate blurring or artifacts.</em></p>
</div>

## Acknowledgements

Our implementation builds upon [VQ-Font](https://github.com/awei669/VQ-Font). We thank the authors for making their code publicly available and our collaborators for their valuable support. The original upstream copyright and MIT license notice are retained in [LICENSE](LICENSE).

<!-- TODO: Confirm the licensing terms for HF-Font modifications and redistributed assets. -->

## Citation

If you find our work useful in your research, please consider citing our paper.

<!-- TODO: Replace the author field and arXiv identifier with the official metadata after the preprint becomes available. -->

```bibtex
@article{chen2026hffont,
  title   = {HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion},
  author  = {Chen, Weiran and [Co-authors]},
  journal = {arXiv preprint arXiv:[ARXIV_ID]},
  year    = {2026}
}
```

## Contact

If you have any questions, please feel free to open an issue in this repository or contact wrchen2023@outlook.com.
