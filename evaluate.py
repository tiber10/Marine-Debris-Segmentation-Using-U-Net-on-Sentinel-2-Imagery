"""
Model evaluation: metrics, confusion matrix, ROC and PR curves.
"""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

from metrics import calculate_segmentation_metrics


def evaluate_model(model, data_loader, device, phase='test'):
    """Evaluate the model on a given data loader.

    Args:
        model: trained nn.Module.
        data_loader: DataLoader to evaluate on.
        device: torch device.
        phase: label for progress bar ('train', 'validation', 'test').

    Returns:
        Dictionary with:
            - metrics: averaged metric values.
            - confusion_matrix: sklearn confusion matrix.
            - roc_curve: (fpr, tpr, auc).
            - pr_curve: (precision, recall, average_precision).
            - predictions, targets, probabilities: flattened arrays.
    """
    model.eval()

    all_preds, all_targets, all_probs = [], [], []
    batch_metrics = []

    with torch.no_grad():
        for data, target in tqdm(data_loader, desc=f"Eval [{phase}]"):
            data, target = data.to(device), target.to(device)
            output = model(data)

            batch_metrics.append(
                calculate_segmentation_metrics(output, target))

            all_preds.extend(
                (output > 0.5).float().cpu().numpy().flatten())
            all_targets.extend(
                target.float().cpu().numpy().flatten())
            all_probs.extend(
                output.cpu().numpy().flatten())

    # Average metrics
    avg = {}
    for key in batch_metrics[0]:
        if key in ('TP', 'TN', 'FP', 'FN'):
            avg[key] = sum(m[key] for m in batch_metrics)
        else:
            avg[key] = np.mean([m[key] for m in batch_metrics])

    targets_arr = np.array(all_targets)
    probs_arr = np.array(all_probs)

    fpr, tpr, _ = roc_curve(targets_arr, probs_arr)
    roc_auc = auc(fpr, tpr)

    prec_curve, rec_curve, _ = precision_recall_curve(targets_arr, probs_arr)
    pr_auc = average_precision_score(targets_arr, probs_arr)

    cm = confusion_matrix(targets_arr, np.array(all_preds))

    return {
        'metrics': avg,
        'confusion_matrix': cm,
        'roc_curve': (fpr, tpr, roc_auc),
        'pr_curve': (prec_curve, rec_curve, pr_auc),
        'predictions': all_preds,
        'targets': all_targets,
        'probabilities': all_probs,
    }
