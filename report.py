"""
Save metrics to CSV and generate a text report.
"""

import os
from datetime import datetime

import pandas as pd

from config import (
    OUTPUT_FOLDER, NUM_BANDS, PATCH_SIZE, BATCH_SIZE, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, DEVICE
)


def save_metrics_csv(results_dict, history):
    """Write training history and final metrics to CSV files."""

    # Training history
    rows = []
    for epoch in range(len(history['train_loss'])):
        row = {
            'epoch': epoch + 1,
            'train_loss': history['train_loss'][epoch],
            'val_loss': history['val_loss'][epoch],
            'learning_rate': history['learning_rates'][epoch],
        }
        for key in history['train_metrics'][epoch]:
            if key in ('TP', 'TN', 'FP', 'FN'):
                continue
            row[f'train_{key}'] = history['train_metrics'][epoch][key]
            row[f'val_{key}'] = history['val_metrics'][epoch][key]
        rows.append(row)

    path = os.path.join(OUTPUT_FOLDER, "metrics", "training_history.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved: {path}")

    # Final metrics per split
    final = []
    for split in ('train', 'validation', 'test'):
        row = {'split': split}
        row.update(results_dict[split]['metrics'])
        final.append(row)

    path = os.path.join(OUTPUT_FOLDER, "metrics", "final_metrics.csv")
    pd.DataFrame(final).to_csv(path, index=False)
    print(f"Saved: {path}")


def generate_report(results_dict, history, training_time, model_params):
    """Write a plain-text summary report."""

    path = os.path.join(OUTPUT_FOLDER, "reports", "report.txt")

    with open(path, 'w', encoding='utf-8') as f:
        sep = "=" * 100
        f.write(f"{sep}\n")
        f.write("Marine Debris Segmentation — Experiment Report\n")
        f.write(f"{sep}\n")
        f.write(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")

        f.write("1. Configuration\n")
        f.write("-" * 100 + "\n")
        f.write(f"Model:              U-Net (128x128)\n")
        f.write(f"Input size:         {PATCH_SIZE}x{PATCH_SIZE}, "
                f"{NUM_BANDS} bands\n")
        f.write(f"Parameters:         {model_params:,} "
                f"(~{model_params/1e6:.2f}M)\n")
        f.write(f"Split:              {TRAIN_RATIO*100:.0f}% / "
                f"{VAL_RATIO*100:.0f}% / {TEST_RATIO*100:.0f}%\n")
        f.write(f"Epochs:             {NUM_EPOCHS}\n")
        f.write(f"Batch size:         {BATCH_SIZE}\n")
        f.write(f"Learning rate:      {LEARNING_RATE}\n")
        f.write(f"Weight decay:       {WEIGHT_DECAY}\n")
        f.write(f"Training time:      {training_time/60:.2f} min\n")
        f.write(f"Device:             {DEVICE}\n\n")

        f.write("2. Results\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'Metric':<35} {'Train':<18} {'Val':<18} {'Test':<18}\n")
        f.write("-" * 100 + "\n")

        test_m = results_dict['test']['metrics']
        for key in sorted(test_m):
            if key in ('TP', 'TN', 'FP', 'FN'):
                continue
            t = results_dict['train']['metrics'][key]
            v = results_dict['validation']['metrics'][key]
            te = test_m[key]
            label = key.replace('_', ' ').title()
            f.write(f"{label:<35} {t:<18.6f} {v:<18.6f} {te:<18.6f}\n")

        f.write("\n3. Confusion Matrices\n")
        f.write("-" * 100 + "\n")
        for split in ('train', 'validation', 'test'):
            cm = results_dict[split]['confusion_matrix']
            f.write(f"\n{split.upper()}:\n")
            f.write(f"  {'':>20} Pred Non-Debris   Pred Debris\n")
            f.write(f"  True Non-Debris:  {cm[0,0]:<18} {cm[0,1]}\n")
            f.write(f"  True Debris:      {cm[1,0]:<18} {cm[1,1]}\n")

        f.write(f"\n{sep}\nEnd of report\n{sep}\n")

    print(f"Saved: {path}")
