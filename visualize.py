"""
Visualization: training curves, confusion matrices, ROC/PR curves,
metric comparisons, and sample predictions.
"""

import os
import random

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from config import OUTPUT_FOLDER


# ---------------------------------------------------------------------------
# Training history (one metric per image)
# ---------------------------------------------------------------------------

def plot_training_metrics(history):
    """Save individual training-metric plots."""
    epochs = range(1, len(history['train_loss']) + 1)

    metric_defs = [
        ('loss',              'Loss',                  '01_training_loss'),
        ('accuracy',          'Accuracy',              '02_training_accuracy'),
        ('precision',         'Precision',             '03_training_precision'),
        ('recall',            'Recall',                '04_training_recall'),
        ('specificity',       'Specificity',           '05_training_specificity'),
        ('f1_score',          'F1-Score',              '06_training_f1_score'),
        ('iou',               'IoU',                   '07_training_iou'),
        ('dice',              'Dice Coefficient',      '08_training_dice'),
        ('balanced_accuracy', 'Balanced Accuracy',     '09_training_balanced_accuracy'),
        ('mcc',               'MCC',                   '10_training_mcc'),
        ('kappa',             "Cohen's Kappa",         '11_training_kappa'),
        ('gmean',             'G-Mean',                '12_training_gmean'),
        ('informedness',      "Youden's J Statistic",  '13_training_informedness'),
        ('markedness',        'Markedness',            '14_training_markedness'),
        ('threat_score',      'Threat Score (CSI)',    '15_training_threat_score'),
    ]

    for key, title, folder in metric_defs:
        if key == 'loss':
            train_vals = history['train_loss']
            val_vals = history['val_loss']
        else:
            train_vals = [m[key] for m in history['train_metrics']]
            val_vals = [m[key] for m in history['val_metrics']]

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(epochs, train_vals, 'b-', lw=2.5, marker='o', ms=3,
                label='Training')
        ax.plot(epochs, val_vals, 'r-', lw=2.5, marker='s', ms=3,
                label='Validation')
        ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
        ax.set_ylabel(title, fontsize=14, fontweight='bold')
        ax.set_title(f'{title} — Training History', fontsize=16,
                     fontweight='bold', pad=20)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, ls='--')
        fig.tight_layout()

        path = os.path.join(OUTPUT_FOLDER, "plots", folder, f"{key}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    # Learning-rate schedule
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(epochs, history['learning_rates'], 'g-', lw=2.5, marker='o',
            ms=3)
    ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel('Learning Rate', fontsize=14, fontweight='bold')
    ax.set_title('Learning Rate Schedule', fontsize=16, fontweight='bold',
                 pad=20)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, ls='--')
    fig.tight_layout()
    path = os.path.join(OUTPUT_FOLDER, "plots", "16_learning_rate",
                        "learning_rate.png")
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("Saved training-metric plots.")


# ---------------------------------------------------------------------------
# Confusion matrices
# ---------------------------------------------------------------------------

def plot_confusion_matrices(results_dict):
    """Save count and percentage confusion matrices for each split."""
    configs = [
        ('train',      'counts',      '20_confusion_matrix_train_counts'),
        ('train',      'percentages', '21_confusion_matrix_train_percentages'),
        ('validation', 'counts',      '22_confusion_matrix_validation_counts'),
        ('validation', 'percentages', '23_confusion_matrix_validation_percentages'),
        ('test',       'counts',      '24_confusion_matrix_test_counts'),
        ('test',       'percentages', '25_confusion_matrix_test_percentages'),
    ]
    labels = ['Non-Debris', 'Debris']

    for split, cm_type, folder in configs:
        cm = results_dict[split]['confusion_matrix']
        fig, ax = plt.subplots(figsize=(10, 8))

        if cm_type == 'counts':
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=labels, yticklabels=labels,
                        cbar_kws={'label': 'Count'},
                        annot_kws={'size': 16, 'weight': 'bold'}, ax=ax)
            subtitle = 'Counts'
        else:
            cm_pct = cm.astype(float) / cm.sum() * 100
            sns.heatmap(cm_pct, annot=True, fmt='.2f', cmap='Greens',
                        xticklabels=labels, yticklabels=labels,
                        cbar_kws={'label': 'Percentage (%)'},
                        annot_kws={'size': 16, 'weight': 'bold'}, ax=ax)
            subtitle = 'Percentages'

        ax.set_title(f'Confusion Matrix — {split.capitalize()} ({subtitle})',
                     fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
        fig.tight_layout()

        path = os.path.join(OUTPUT_FOLDER, "plots", folder,
                            f"confusion_matrix_{split}_{cm_type}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    print("Saved confusion-matrix plots.")


# ---------------------------------------------------------------------------
# ROC and Precision-Recall curves
# ---------------------------------------------------------------------------

def plot_roc_pr_curves(results_dict):
    """Save ROC and PR curve plots."""
    colors = {'train': '#1f77b4', 'validation': '#ff7f0e', 'test': '#2ca02c'}

    # ROC
    fig, ax = plt.subplots(figsize=(10, 10))
    for split in ('train', 'validation', 'test'):
        fpr, tpr, roc_auc = results_dict[split]['roc_curve']
        ax.plot(fpr, tpr, color=colors[split], lw=3,
                label=f'{split.capitalize()} (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    ax.set_title('ROC Curves', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, alpha=0.3, ls='--')
    fig.tight_layout()
    path = os.path.join(OUTPUT_FOLDER, "plots", "30_roc_curve",
                        "roc_curve.png")
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Precision-Recall
    fig, ax = plt.subplots(figsize=(10, 10))
    for split in ('train', 'validation', 'test'):
        prec, rec, pr_auc = results_dict[split]['pr_curve']
        ax.plot(rec, prec, color=colors[split], lw=3,
                label=f'{split.capitalize()} (AP = {pr_auc:.4f})')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel('Recall', fontsize=14, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=14, fontweight='bold')
    ax.set_title('Precision-Recall Curves', fontsize=16, fontweight='bold',
                 pad=20)
    ax.legend(loc='lower left', fontsize=12)
    ax.grid(True, alpha=0.3, ls='--')
    fig.tight_layout()
    path = os.path.join(OUTPUT_FOLDER, "plots", "31_precision_recall_curve",
                        "precision_recall_curve.png")
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print("Saved ROC and PR curve plots.")


# ---------------------------------------------------------------------------
# Metric comparison bar charts
# ---------------------------------------------------------------------------

def plot_metric_comparisons(results_dict):
    """Bar charts comparing each key metric across splits."""
    key_metrics = [
        ('accuracy',          'Accuracy'),
        ('precision',         'Precision'),
        ('recall',            'Recall'),
        ('specificity',       'Specificity'),
        ('f1_score',          'F1-Score'),
        ('iou',               'IoU'),
        ('dice',              'Dice Coefficient'),
        ('balanced_accuracy', 'Balanced Accuracy'),
        ('mcc',               'MCC'),
        ('kappa',             "Cohen's Kappa"),
    ]
    split_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for mkey, mname in key_metrics:
        fig, ax = plt.subplots(figsize=(10, 7))
        splits = ['train', 'validation', 'test']
        vals = [results_dict[s]['metrics'][mkey] for s in splits]
        bars = ax.bar(splits, vals, color=split_colors, alpha=0.8,
                      edgecolor='black', lw=2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{v:.4f}', ha='center', va='bottom', fontsize=12,
                    fontweight='bold')
        ax.set_ylabel(mname, fontsize=14, fontweight='bold')
        ax.set_xlabel('Split', fontsize=14, fontweight='bold')
        ax.set_title(f'{mname} — Comparison Across Splits', fontsize=16,
                     fontweight='bold', pad=20)
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3, axis='y', ls='--')
        fig.tight_layout()

        path = os.path.join(OUTPUT_FOLDER, "plots", "40_metric_comparisons",
                            f"{mkey}_comparison.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    print("Saved metric-comparison bar charts.")


# ---------------------------------------------------------------------------
# Sample predictions
# ---------------------------------------------------------------------------

def plot_predictions(model, dataset, device, num_samples=20):
    """Save individual 4-panel prediction visualizations."""
    model.eval()
    indices = random.sample(range(len(dataset)),
                            min(num_samples, len(dataset)))

    with torch.no_grad():
        for idx, si in enumerate(indices):
            data, target = dataset[si]
            output = model(data.unsqueeze(0).to(device))

            inp = data.numpy()
            gt = target.squeeze().numpy()
            prob = output.squeeze().cpu().numpy()
            pred = (prob > 0.5).astype(np.float32)

            fig, axes = plt.subplots(2, 2, figsize=(14, 14))

            # RGB composite (first 3 bands)
            rgb = inp[:3].transpose(1, 2, 0)
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
            axes[0, 0].imshow(rgb)
            axes[0, 0].set_title('Input (RGB)', fontsize=14,
                                 fontweight='bold')
            axes[0, 0].axis('off')

            im1 = axes[0, 1].imshow(gt, cmap='RdYlGn', vmin=0, vmax=1)
            axes[0, 1].set_title('Ground Truth', fontsize=14,
                                 fontweight='bold')
            axes[0, 1].axis('off')
            plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

            im2 = axes[1, 0].imshow(prob, cmap='RdYlGn', vmin=0, vmax=1)
            axes[1, 0].set_title('Prediction (Probability)', fontsize=14,
                                 fontweight='bold')
            axes[1, 0].axis('off')
            plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

            im3 = axes[1, 1].imshow(pred, cmap='RdYlGn', vmin=0, vmax=1)
            axes[1, 1].set_title('Prediction (Binary, t=0.5)', fontsize=14,
                                 fontweight='bold')
            axes[1, 1].axis('off')
            plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

            fig.suptitle(f'Sample {idx+1}', fontsize=16, fontweight='bold')
            fig.tight_layout()

            path = os.path.join(OUTPUT_FOLDER, "plots", "50_predictions",
                                f"prediction_{idx+1:03d}.png")
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plt.close(fig)

    print(f"Saved {len(indices)} prediction samples.")
