<div align="center">

# TriSynNet

**Beyond Decoupled Augmentation: Co-Designing Semantic Frequency and Deformable Mixing for Semi-Supervised Polyp Segmentation**

Minh-Ngoc Luong, Van-Truong Pham, Quang-Huy Nguyen, Thi-Thao Tran

*Applied Soft Computing*, vol. 208, 117030, 2027

[![Paper](https://img.shields.io/badge/Paper-Applied%20Soft%20Computing-orange.svg)](https://doi.org/10.1016/j.asoc.2026.117030)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/anduri/five-polypdataset)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Data](#data) · [Citation](#citation)

</div>

---

Pixel-level annotation of colonoscopy frames is expensive, so polyp segmentation often has to learn from a small labeled set and a large unlabeled pool. TriSynNet builds on Mean Teacher consistency training and pairs each augmentation with a loss term designed for the perturbation it introduces.

- **SAFPM** retrieves directional frequency profiles from a memory bank, using encoder features as keys, and blends them into each unlabeled image.
- **D-BioMix** pastes a labeled lesion into an unlabeled image after luminance matching and a smooth deformable warp, following the lesion contour rather than a rectangle.
- **TriSynergy Loss** adds a Local Affinity term (for SAFPM) and an Edge Alignment term (for D-BioMix) to BCE+Dice.

TriSynNet has the highest Dice among eleven methods on all five test sets at both 5% and 10% labeled data (seed 42). Its inference cost equals that of the ResNet34-UNet backbone.

## Method

```mermaid
flowchart LR
    L["<b>Labeled</b><br/>x<sup>l</sup>, y<sup>l</sup>"]
    U["<b>Unlabeled</b><br/>x<sup>u</sup>"]

    L -->|"profile + teacher embedding"| BANK[("SAFPM<br/>memory bank")]
    U -->|"weak view"| T["<b>Teacher</b><br/>EMA of student"]
    T -->|"threshold at τ"| PL["pseudo-label<br/>+ entropy reliability"]

    BANK --> SAFPM["SAFPM<br/>harmonization"]
    U -->|"strong view"| SAFPM
    SAFPM --> MIX["D-BioMix<br/>warp · LAB · mix"]
    L --> MIX
    PL --> MIX
    MIX -->|"teacher pass on composite"| XY["mixed image<br/>+ union label"]

    XY --> S["<b>Student</b><br/>ResNet34-UNet"]
    L --> S
    S --> LOSS["BCE+Dice · Affinity · Edge"]
    S -.->|"EMA"| T
```

<details>
<summary><b>Components in detail</b></summary>

<br/>

| Component | Module | Mechanism | Paired loss term |
| :-- | :-- | :-- | :-- |
| **SAFPM**<br/>Semantic-Aware Frequency Profile Matching | `models/safpm.py` | A memory bank of *directional* frequency profiles (Laplacian high-frequency band → FFT → $K$ angular sectors), each keyed by an encoder feature embedding. Softmax attention over the embeddings retrieves a prior for each unlabeled image, which is blended into the amplitude spectrum of its high-frequency band with strength $\gamma_c = 0.05 + 0.15\tanh(d_c)$; the phase is kept. "Semantic" refers to this feature conditioning: the stored profiles are not assumed to correspond to lesion-morphology or tissue categories. | `LocalAffinityLoss` |
| **D-BioMix**<br/>Deformable Bio-Harmonized Mixing | `models/d_biomix.py` | Pastes a labeled source lesion into an unlabeled target after LAB luminance matching and a sparse $G \times G$ control-point warp (bicubic upsampling), then applies SAFPM harmonization to the composite. The pasted region follows the warped lesion mask rather than a rectangle. | `EdgeAlignmentLoss` |
| **TriSynergy Loss** | `losses.py` | Curriculum-weighted sum of BCE+Dice, a Local Affinity term designed for spectral perturbation, and an Edge Alignment term on 3×3 Sobel gradients, weighted by an entropy-based reliability mask. | — |

</details>

<details>
<summary><b>Training iteration, step by step</b></summary>

<br/>

Per iteration (`PolypSSLSystem.training_step`):

1. The teacher predicts the weak view of the unlabeled batch; thresholding at τ gives the pseudo-label, and the binary entropy of the prediction gives the reliability mask $\mathcal{M} = 1 - \mathrm{clamp}(H/\log 2, 0, 1)$.
2. Teacher features of the labeled batch update the SAFPM memory bank (direct filling, then EMA refinement of the nearest slot).
3. SAFPM harmonizes the strong view of the unlabeled batch, using the student embedding of that view as the retrieval query.
4. D-BioMix mixes the labeled strong view into the harmonized unlabeled view. The mixed label is the union of the target pseudo-label, the warped source mask, and a teacher prediction on the composite; the reliability mask is set to 1 inside the pasted region.
5. The student is optimized on the labeled view (supervised BCE+Dice) and on the mixed sample (TriSynergy), with the consistency weight λ(t) ramping linearly from 0 to 1 over the first 20 epochs.

No gradient flows through the bank, the retrieval, D-BioMix, or the teacher. Neither SAFPM nor D-BioMix is used at inference, so inference cost equals that of the backbone.

</details>

## Results

**Dice / IoU (%) with 10% labeled data** (129 labeled / 1,161 unlabeled, seed 42). Bold marks the best and underline the second-best value of each metric.

| Method | Kvasir-SEG | CVC-ClinicDB | ETIS | CVC-ColonDB | CVC-300 |
| :-- | :--: | :--: | :--: | :--: | :--: |
| Mean Teacher | 85.67 / 77.88 | 78.58 / 69.82 | 66.45 / 57.71 | 72.97 / 63.13 | 86.71 / 78.57 |
| UAMT | 86.38 / 79.87 | 77.70 / 70.51 | 64.10 / 55.30 | 71.65 / 62.83 | 85.32 / 77.33 |
| AD-MT | 86.22 / 79.09 | 76.21 / 67.94 | 69.33 / 59.89 | 75.26 / 66.36 | 83.28 / 74.46 |
| DTC | 81.11 / 71.72 | 70.37 / 61.14 | 52.34 / 43.01 | 66.95 / 57.73 | 84.74 / 75.95 |
| PH-Net | 87.33 / 80.24 | 80.13 / 72.73 | 68.34 / 57.55 | 75.90 / 66.72 | <ins>87.81</ins> / 80.05 |
| BAMT | 86.66 / 79.74 | 81.12 / 74.26 | 63.99 / 55.18 | 71.38 / 62.55 | 85.63 / 77.26 |
| UACLMI | 86.55 / 79.64 | 82.18 / 74.63 | <ins>70.03</ins> / **61.52** | <ins>76.83</ins> / <ins>67.87</ins> | 87.12 / 79.39 |
| SDS | 88.16 / <ins>81.48</ins> | 81.41 / 74.25 | 66.57 / 57.70 | 74.90 / 66.35 | 85.82 / 77.64 |
| FPGM | <ins>88.23</ins> / 81.47 | <ins>84.04</ins> / <ins>77.70</ins> | 64.10 / 55.29 | 75.10 / 66.58 | 87.62 / <ins>80.41</ins> |
| PolypMixNet | 86.71 / 79.68 | 79.19 / 72.50 | 61.89 / 52.44 | 74.91 / 66.20 | 83.06 / 75.09 |
| **TriSynNet (ours)** | **89.55** / **83.20** | **86.08** / **79.42** | **70.36** / <ins>61.23</ins> | **77.40** / **68.66** | **89.06** / **81.92** |

All methods share the ResNet34-UNet backbone, the [data partition](#data), and the training configuration. Kvasir-SEG and CVC-ClinicDB are held-in test sets; ETIS, CVC-ColonDB, and CVC-300 are held out from training, model selection, and tuning.

<details>
<summary><b>Results with 5% labeled data</b></summary>

<br/>

Dice / IoU (%), 64 labeled / 1,226 unlabeled, seed 42.

| Method | Kvasir-SEG | CVC-ClinicDB | ETIS | CVC-ColonDB | CVC-300 |
| :-- | :--: | :--: | :--: | :--: | :--: |
| Mean Teacher | 84.46 / 77.22 | 78.23 / 71.13 | 63.75 / 55.38 | 72.69 / 63.31 | 85.07 / 76.61 |
| UAMT | 85.82 / 78.21 | 76.79 / 69.19 | 60.48 / 51.24 | 71.76 / 62.35 | 82.23 / 72.30 |
| AD-MT | 86.83 / 79.28 | <ins>81.14</ins> / <ins>73.75</ins> | <ins>65.68</ins> / <ins>55.96</ins> | 74.88 / 65.82 | 86.03 / 77.81 |
| DTC | 80.68 / 71.43 | 72.75 / 63.75 | 51.52 / 42.56 | 66.22 / 55.92 | 83.41 / 74.85 |
| PH-Net | 86.11 / 78.47 | 78.22 / 69.28 | 63.28 / 53.06 | 70.35 / 60.99 | 85.34 / 76.46 |
| BAMT | 85.46 / 78.23 | 75.06 / 68.33 | 61.59 / 52.51 | 70.76 / 61.51 | 87.01 / 79.37 |
| UACLMI | 84.45 / 77.03 | 78.97 / 70.90 | 64.38 / 55.16 | <ins>75.52</ins> / <ins>66.20</ins> | 87.28 / 79.38 |
| SDS | 86.85 / 79.76 | 77.46 / 70.99 | 59.98 / 51.76 | 71.74 / 63.56 | <ins>87.32</ins> / <ins>80.16</ins> |
| FPGM | <ins>87.46</ins> / <ins>80.34</ins> | 80.66 / 72.99 | 64.52 / 55.38 | 74.27 / 65.42 | 87.23 / 78.76 |
| PolypMixNet | 84.75 / 77.13 | 77.20 / 69.70 | 59.93 / 50.17 | 70.56 / 62.02 | 83.43 / 75.67 |
| **TriSynNet (ours)** | **87.82** / **80.69** | **82.89** / **75.37** | **65.91** / **57.40** | **77.16** / **67.82** | **88.27** / **80.77** |

</details>

<details>
<summary><b>All metrics of TriSynNet</b></summary>

<br/>

Region metrics in %, HD95 and ASSD in pixels at 256×256.

**10% labeled**

| Test set | Dice | IoU | Precision | Recall | HD95 ↓ | ASSD ↓ | Boundary IoU | Boundary F1 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Kvasir-SEG | 89.55 | 83.20 | 93.00 | 88.75 | 22.36 | 5.72 | 0.606 | 0.705 |
| CVC-ClinicDB | 86.08 | 79.42 | 90.92 | 86.51 | 13.70 | 4.12 | 0.617 | 0.712 |
| ETIS | 70.36 | 61.23 | 70.13 | 79.41 | 43.18 | 15.51 | 0.487 | 0.548 |
| CVC-ColonDB | 77.40 | 68.66 | 81.54 | 81.38 | 27.77 | 10.47 | 0.502 | 0.539 |
| CVC-300 | 89.06 | 81.92 | 86.72 | 94.06 | 14.53 | 4.05 | 0.661 | 0.754 |

**5% labeled**

| Test set | Dice | IoU | Precision | Recall | HD95 ↓ | ASSD ↓ | Boundary IoU | Boundary F1 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Kvasir-SEG | 87.82 | 80.69 | 92.22 | 86.17 | 23.84 | 6.44 | 0.555 | 0.635 |
| CVC-ClinicDB | 82.89 | 75.37 | 89.70 | 80.99 | 25.56 | 8.77 | 0.570 | 0.647 |
| ETIS | 65.91 | 57.40 | 75.45 | 69.54 | 39.59 | 14.27 | 0.450 | 0.501 |
| CVC-ColonDB | 77.16 | 67.82 | 83.98 | 77.50 | 28.91 | 10.01 | 0.487 | 0.531 |
| CVC-300 | 88.27 | 80.77 | 86.82 | 92.50 | 13.86 | 4.02 | 0.637 | 0.712 |

</details>

<details>
<summary><b>Ablation and variability across seeds</b></summary>

<br/>

**Component ablation** (Dice / IoU in %, 10% labeled, seed 42):

| SAFPM | D-BioMix | TriSynergy | Kvasir-SEG | CVC-ClinicDB | ETIS |
| :--: | :--: | :--: | :--: | :--: | :--: |
| | | | 85.67 / 77.88 | 78.58 / 69.82 | 66.45 / 57.71 |
| ✓ | | | 87.86 / 80.90 | 85.03 / 77.72 | 69.06 / 60.03 |
| ✓ | ✓ | | 88.52 / 81.58 | 85.41 / 78.12 | 69.41 / 60.29 |
| ✓ | ✓ | ✓ | **89.55** / **83.20** | **86.08** / **79.42** | **70.36** / **61.23** |

In a five-seed factorial study on Kvasir-SEG (10% labeled), each component added alone increases Dice, while the 95% confidence intervals of the interactions in the three tested pairings include zero. "Co-design" therefore describes how the loss terms are formulated, not a measured synergy. See the paper for the full analysis.

**Variability across seeds.** On Kvasir-SEG with 10% labeled data, over five seeds (42, 123, 2024, 777, 3407), the mean ± SD of Dice is 89.37 ± 0.14 for TriSynNet, 88.35 ± 0.26 for FPGM, 88.01 ± 0.39 for SDS, and 86.99 ± 0.67 for UACLMI.

</details>

<details>
<summary><b>Evaluation protocol</b></summary>

<br/>

`trisynnet/metrics.py` reports region-overlap and boundary-specific metrics on binarized predictions (threshold 0.5), at 256×256.

| Metric | Definition |
| :-- | :-- |
| **Dice**, **IoU**, **Precision**, **Recall** | Per-image region overlap, averaged over images. A small constant (1e-8) is added to numerator and denominator, so an empty prediction gives Precision = 1. |
| **HD95**, **ASSD** | 95th-percentile Hausdorff distance and average symmetric surface distance between mask boundaries, in pixels. |
| **Boundary IoU** | Cheng *et al.*, CVPR 2021, with the band width set to 2% of the image diagonal. |
| **Boundary F1** | Boundary precision/recall at a 2-pixel tolerance. |

When exactly one of prediction and ground truth is empty, HD95 and ASSD are undefined (`nan`) and excluded from the mean; `aggregate_boundary_metrics` returns `n_total` and `n_excluded_nan` with each mean.

</details>

## Quick start

Requires Python ≥ 3.9 and PyTorch ≥ 2.0.

```bash
git clone https://github.com/Ngoc-LM/SSL4PolypSeg.git && cd SSL4PolypSeg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `polypData.npz` from [Kaggle](https://www.kaggle.com/datasets/anduri/five-polypdataset) into `data/`, then:

```bash
# Train from scratch (10% labeled, seed 42)
python train.py --mode new --data_path data/polypData.npz --labeled_ratio 0.1 --seed 42

# Resume an interrupted run (restores weights, teacher, SAFPM bank, optimizer and scheduler)
python train.py --mode resume --data_path data/polypData.npz --resume_ckpt checkpoints/last.ckpt

# Evaluate a checkpoint on every test split in the archive
python train.py --mode test --data_path data/polypData.npz --resume_ckpt checkpoints/<best>.ckpt
```

The test step prints, per test set, Dice, IoU, Precision and Recall (%), HD95 and ASSD (pixels), and Boundary IoU and Boundary F1, together with the number of images for which HD95/ASSD are undefined.

Trained checkpoints are not included in this repository yet.

<details>
<summary><b>Ablation flags</b></summary>

<br/>

| Configuration | Flags |
| :-- | :-- |
| Full TriSynNet | *(defaults)* |
| w/o SAFPM (D-BioMix without spectral harmonization) | `--no_safpm` |
| w/o D-BioMix | `--no_d_biomix` |
| w/o TriSynergy loss (BCE+Dice consistency only) | `--loss_type bce_dice` |
| Mean Teacher baseline | `--no_safpm --no_d_biomix --loss_type bce_dice` |

</details>

<details>
<summary><b>Configuration</b></summary>

<br/>

Defaults in `trisynnet/config.py` follow Section 4.2 and the equations of Section 3 of the paper.

| Group | Parameters | Values |
| :-- | :-- | :-- |
| **Data** | `img_size` / `val_size` · `labeled_ratio` | 256 / 256 · 0.1 |
| | `batch_train` (32 labeled + 32 unlabeled) / `batch_val` | 64 / 8 |
| **SAFPM** | `bank_size` · `feature_dim` · `num_sectors` · `pyramid_levels` | 50 · 512 · 8 · 3 |
| | `safpm_base_gamma` → `safpm_max_gamma` · `gamma_scale` · `safpm_temperature` · `bank_ema_alpha` | 0.05 → 0.20 · 1.0 · 0.07 · 0.99 |
| **D-BioMix** | `grid_size` · `deform_magnitude` · `mix_prob` | 6 · 0.15 · 0.5 |
| **TriSynergy** | `edge_gradient` · curriculum $w_{corr} = 1 - 0.5\rho$, $w_{edge} = 0.1 + 0.9\rho$ | `sobel` |
| **Mean Teacher** | `ema_alpha` · `rampup_epochs` (linear) · `tau` | 0.99 · 20 · 0.85 |
| **Optimization** | AdamW (`adamw_eps` 1e-10) + `ReduceLROnPlateau` on validation Dice | factor 0.5, patience 7 |
| | `lr` → `min_lr` · `weight_decay` · `max_epochs` · `early_stop_patience` | 1e-4 → 1e-7 · 1e-4 · 100 · 20 |
| | `precision` · `grad_clip_norm` · `seed` | `32` · 1.0 · 42 |

**Implementation options.** `--edge_gradient forward_diff` replaces the 3×3 Sobel operator of the Edge Alignment term with forward finite differences, and `--gamma_scale` sets the factor inside $\tanh(\cdot)$ of the adaptive blending strength.

</details>

<details>
<summary><b>Environment and versions</b></summary>

<br/>

The experiments in the paper used PyTorch 2.10.0, PyTorch Lightning 2.6.5 and CUDA 12.8 on a single NVIDIA Tesla T4 (16 GB), in full FP32 precision. The ResNet-34 encoder is initialized with ImageNet weights from `torchvision`, which are downloaded on first use.

In `albumentations` ≥ 2.0, the `var_limit` argument of `GaussNoise` (used in the strong augmentation) is not recognized and the transform falls back to its default noise level. Use the `albumentations` version of your environment consistently when comparing runs.

</details>

<details>
<summary><b>Repository layout</b></summary>

<br/>

```
trisynnet/
├── models/
│   ├── backbone.py     # ResNet34UNet, ResNet34UNet_SSL (+ extract_features)
│   ├── safpm.py        # frequency-profile bank + adaptive harmonization
│   └── d_biomix.py     # LAB matching, control-point warp, mixing
├── data/dataset.py     # SemiSupervisedPolypDS, build_semisup_loaders
├── losses.py           # LocalAffinity, EdgeAlignment, TriSynergy, BceDice
├── metrics.py          # Dice/IoU/Pre/Rec + HD95/ASSD/Boundary IoU/Boundary F1
├── config.py           # TrainingConfig
└── system.py           # PolypSSLSystem, PolypDataModule
train.py                # CLI: new / resume / test
```

</details>

## Data

The five datasets are stored as arrays of a single archive, available at <https://www.kaggle.com/datasets/anduri/five-polypdataset> (`polypData.npz`, SHA-256 `c993aca56e8caf4e1b433ddd235608a0dba65a4929d0bffd9a15cc83a356d025`). Each split is stored under `{split}_img` / `{split}_msk`:

| Key prefix | Images | Role |
| :-- | --: | :-- |
| `train` | 1,290 | Training pool (Kvasir-SEG + CVC-ClinicDB), split into labeled and unlabeled subsets by `labeled_ratio` and `seed`. |
| `val` | 160 | Held-in validation set (100 Kvasir-SEG + 60 CVC-ClinicDB); the only split used for checkpoint selection, early stopping, and learning-rate scheduling. |
| `test_kvasir`, `test_clinic` | 100, 62 | Held-in test sets. |
| `test_etis`, `test_colon`, `test_cvc300` | 196, 380, 60 | Held-out test sets (ETIS, CVC-ColonDB, CVC-300), not used for training, model selection, or tuning. |

<details>
<summary><b>Format and labeled/unlabeled split</b></summary>

<br/>

**Format.** Images are BGR `uint8` (OpenCV convention); masks may be `{0,1}` or `{0,255}` and are normalized on load. Each training sample yields a weak geometric view for the teacher (flips, rot90, affine) and a strong photometric view for the student (RGB shift, brightness–contrast, HSV jitter, Gaussian noise, Gaussian blur).

**Labeled/unlabeled split.** `build_semisup_loaders` shuffles the 1,290 training indices with `numpy.random.default_rng(seed)` and takes the first `int(1290 × labeled_ratio)` as labeled: with `seed=42`, 64 labeled / 1,226 unlabeled at 5% and 129 / 1,161 at 10%.

`guard_val_dataset()` raises an error if `config.val_dataset` is anything other than `"val"`, so the test splits cannot be used for model selection; they are read only by the test step.

</details>

## Citation

If you find this work useful, please cite:

```bibtex
@article{luong2027trisynnet,
  title   = {Beyond decoupled augmentation: Co-designing semantic frequency and deformable mixing for semi-supervised polyp segmentation},
  author  = {Luong, Minh-Ngoc and Pham, Van-Truong and Nguyen, Quang-Huy and Tran, Thi-Thao},
  journal = {Applied Soft Computing},
  volume  = {208},
  pages   = {117030},
  year    = {2027},
  doi     = {10.1016/j.asoc.2026.117030}
}
```

## Acknowledgments

This research is funded by the Vietnam National Foundation for Science and Technology Development (NAFOSTED) under grant number 102.05-2025.22.

## License

Released under the MIT License — see [LICENSE](LICENSE).
