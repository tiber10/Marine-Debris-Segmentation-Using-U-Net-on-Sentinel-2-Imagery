"""
Segmentation metrics computation.
"""

import numpy as np
from sklearn.metrics import (
    jaccard_score, matthews_corrcoef, cohen_kappa_score
)


def calculate_segmentation_metrics(predictions, targets, threshold=0.5):
    """Calculate binary segmentation metrics from model outputs.

    Args:
        predictions: torch tensor of predicted probabilities.
        targets: torch tensor of ground-truth binary labels.
        threshold: binarization threshold.

    Returns:
        Dictionary of metric names to values.
    """
    pred_flat = (predictions > threshold).float().view(-1).cpu().numpy()
    target_flat = targets.float().view(-1).cpu().numpy()

    TP = np.sum((pred_flat == 1) & (target_flat == 1))
    TN = np.sum((pred_flat == 0) & (target_flat == 0))
    FP = np.sum((pred_flat == 1) & (target_flat == 0))
    FN = np.sum((pred_flat == 0) & (target_flat == 1))

    eps = 1e-7

    tpr = TP / (TP + FN + eps)          # recall / sensitivity
    tnr = TN / (TN + FP + eps)          # specificity
    fpr = FP / (FP + TN + eps)
    fnr = FN / (FN + TP + eps)
    ppv = TP / (TP + FP + eps)          # precision
    npv = TN / (TN + FN + eps)

    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    f1 = 2 * TP / (2 * TP + FP + FN + eps)
    iou = TP / (TP + FP + FN + eps)
    dice = f1                            # Dice == F1 for binary segmentation
    balanced_accuracy = (tpr + tnr) / 2

    mcc = (matthews_corrcoef(target_flat, pred_flat)
           if len(np.unique(target_flat)) > 1 else 0.0)
    jaccard = jaccard_score(target_flat, pred_flat, average='binary',
                            zero_division=0)
    try:
        kappa = cohen_kappa_score(target_flat, pred_flat)
    except Exception:
        kappa = 0.0

    fdr = FP / (FP + TP + eps)
    fomr = FN / (FN + TN + eps)
    plr = tpr / (fpr + eps)
    nlr = fnr / (tnr + eps)
    dor = plr / (nlr + eps)
    gmean = np.sqrt(tpr * tnr)
    f2 = 5 * TP / (5 * TP + 4 * FN + FP + eps)
    f05 = 1.25 * TP / (1.25 * TP + 0.25 * FN + FP + eps)
    threat_score = iou                   # CSI == IoU for binary case
    fm_index = np.sqrt(ppv * tpr)
    markedness = ppv + npv - 1
    informedness = tpr + tnr - 1
    prevalence = (TP + FN) / (TP + TN + FP + FN + eps)

    return {
        'accuracy': accuracy,
        'precision': ppv,
        'recall': tpr,
        'specificity': tnr,
        'sensitivity': tpr,
        'f1_score': f1,
        'iou': iou,
        'dice': dice,
        'jaccard': jaccard,
        'balanced_accuracy': balanced_accuracy,
        'mcc': mcc,
        'kappa': kappa,
        'TP': int(TP), 'TN': int(TN), 'FP': int(FP), 'FN': int(FN),
        'tpr': tpr, 'tnr': tnr, 'fpr': fpr, 'fnr': fnr,
        'fall_out': fpr,
        'miss_rate': fnr,
        'ppv': ppv, 'npv': npv,
        'fdr': fdr, 'fomr': fomr,
        'plr': plr, 'nlr': nlr, 'dor': dor,
        'gmean': gmean,
        'f2_score': f2, 'f05_score': f05,
        'threat_score': threat_score,
        'fm_index': fm_index,
        'markedness': markedness,
        'informedness': informedness,
        'prevalence': prevalence,
    }
