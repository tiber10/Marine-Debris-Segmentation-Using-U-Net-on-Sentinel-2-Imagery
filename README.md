# Marine Debris Segmentation Using U-Net on Sentinel-2 Imagery

## Overview

A deep learning pipeline for pixel-level marine debris detection in Sentinel-2 multispectral satellite imagery. The approach uses a U-Net architecture trained on 128x128 patches derived from the MARIDA and MADOS datasets, performing binary segmentation to distinguish marine debris from non-debris regions.

### Key Results (Test Set, 5-Run Average)

| Metric    | Mean   | 90% CI          |
|-----------|--------|-----------------|
| F1-Score  | 0.8811 | [0.8661, 0.8960] |
| IoU       | 0.8035 | [0.7754, 0.8316] |
| Precision | 0.8768 | [0.8605, 0.8930] |
| Recall    | 0.8895 | [0.8680, 0.9111] |
| Accuracy  | 0.9961 | [0.9951, 0.9971] |

## Repository Structure

```
.
├── config.py       # Hyperparameters, paths, and output directory setup
├── dataset.py      # Patch extraction from TIFF files and PyTorch Dataset
├── model.py        # U-Net architecture (128x128 input, 11-band)
├── train.py        # Training loop with two-phase cosine LR and early stopping
├── evaluate.py     # Model evaluation with metrics, ROC, and PR curves
├── metrics.py      # Comprehensive binary segmentation metrics
├── visualize.py    # Training curves, confusion matrices, and predictions
├── report.py       # CSV export and text report generation
├── utils.py        # TIFF I/O, normalization, and upscaling utilities
├── main.py         # End-to-end pipeline entry point
├── results/        # Pre-computed statistical analysis from multi-run experiments
└── requirements.txt
```

## Method

1. **Patch Extraction**: 16x16 patches are extracted from 256x256 Sentinel-2 scenes using a sliding window (stride 8), then upscaled to 128x128 via bicubic interpolation (spectral) and nearest-neighbor interpolation (labels).
2. **Class Balancing**: Debris patches are ranked by debris-pixel count and the top candidates are selected; non-debris patches are randomly sampled at a 2:1 ratio.
3. **Data Split**: 75% train / 15% validation / 15% test with stratified shuffling.
4. **Architecture**: Standard U-Net with 4 encoder/decoder stages, batch normalization, and skip connections (~31M parameters).
5. **Loss Function**: Composite loss combining BCE + Dice + Focal (α=0.5, β=0.3, γ=0.2).
6. **Training**: AdamW optimizer with two-phase cosine learning rate schedule (η₁=0.2, η₂=0.1, ρ=0.7), gradient clipping at 1.0, and early stopping with patience 15. Trained for 100 epochs.
7. **Evaluation**: Evaluation metrics include accuracy, precision, recall, F1, IoU, Dice, MCC, Cohen's Kappa, and ROC/PR curves.

## Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA-capable GPU (recommended)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

This pipeline expects data from the [MARIDA](https://github.com/marine-debris/marine-debris.github.io) and [MADOS](https://marine-debris.github.io/) datasets. Place the TIFF files in a `Final_data/` directory (or update `DATASET_PATH` in `config.py`):

```
Final_data/
├── marida_patch_*_cl.tif      # Classification maps
├── marida_patch_*.tif         # 11-band Sentinel-2 spectral data
├── mados_patch_*_cl.tif
└── mados_patch_*.tif
```

## Usage

Run the full pipeline:

```bash
python main.py
```

This will:
1. Extract and upscale patches (cached after first run)
2. Split into train/validation/test sets
3. Train the U-Net model
4. Evaluate on all splits
5. Generate plots and reports

All outputs are saved to `Result_128/`.

## Configuration

Key hyperparameters can be modified in [config.py](config.py):

| Parameter          | Default | Description                                          |
|--------------------|---------|------------------------------------------------------|
| `PATCH_SIZE`       | 128     | Input spatial resolution                             |
| `NUM_BANDS`        | 11      | Sentinel-2 spectral bands                            |
| `BATCH_SIZE`       | 16      | Training batch size                                  |
| `NUM_EPOCHS`       | 100     | Total training epochs                                |
| `LEARNING_RATE`    | 8e-4    | Initial learning rate                                |
| `WEIGHT_DECAY`     | 1.5e-4  | AdamW weight decay                                   |
| Loss Function      | —       | Composite: BCE + Dice + Focal (α=0.5, β=0.3, γ=0.2) |
| LR Schedule        | —       | Two-phase cosine (η₁=0.2, η₂=0.1, ρ=0.7)           |
| Gradient Clipping  | 1.0     | Max gradient norm                                    |
| Early Stopping     | 15      | Patience (epochs without improvement)                |



## License

MIT

