"""
Training loop with warmup + cosine annealing schedule.
"""

import gc
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import LEARNING_RATE, WEIGHT_DECAY, WARMUP_EPOCHS
from metrics import calculate_segmentation_metrics


def train_model(model, train_loader, val_loader, device, num_epochs,
                class_weight):
    """Train the model and return training history.

    Args:
        model: nn.Module to train.
        train_loader: DataLoader for training set.
        val_loader: DataLoader for validation set.
        device: torch device.
        num_epochs: total training epochs.
        class_weight: positive-class weight for BCE loss.

    Returns:
        model: trained model.
        history: dict with loss, metrics, and learning-rate logs.
        training_time: elapsed wall-clock time in seconds.
    """
    criterion = nn.BCELoss(reduction='none')
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)

    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = (epoch - WARMUP_EPOCHS) / (num_epochs - WARMUP_EPOCHS)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = {
        'train_loss': [], 'val_loss': [],
        'train_metrics': [], 'val_metrics': [],
        'learning_rates': [],
    }

    best_val_f1 = 0.0
    start = time.time()

    for epoch in range(num_epochs):
        # --- Training ---
        model.train()
        epoch_loss = 0.0
        batch_metrics = []

        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch+1}/{num_epochs} [train]")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)

            loss_map = criterion(output, target)
            weights = torch.where(target == 1, class_weight, 1.0)
            loss = (loss_map * weights).mean()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            m = calculate_segmentation_metrics(output.detach(), target.detach())
            batch_metrics.append(m)
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             f1=f"{m['f1_score']:.4f}")

        avg_train_loss = epoch_loss / len(train_loader)
        avg_train_m = _average_metrics(batch_metrics)

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_batch_metrics = []

        with torch.no_grad():
            pbar = tqdm(val_loader,
                        desc=f"Epoch {epoch+1}/{num_epochs} [val]  ")
            for data, target in pbar:
                data, target = data.to(device), target.to(device)
                output = model(data)

                loss_map = criterion(output, target)
                weights = torch.where(target == 1, class_weight, 1.0)
                loss = (loss_map * weights).mean()
                val_loss += loss.item()

                m = calculate_segmentation_metrics(output, target)
                val_batch_metrics.append(m)
                pbar.set_postfix(loss=f"{loss.item():.4f}",
                                 f1=f"{m['f1_score']:.4f}")

        avg_val_loss = val_loss / len(val_loader)
        avg_val_m = _average_metrics(val_batch_metrics)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_metrics'].append(avg_train_m)
        history['val_metrics'].append(avg_val_m)
        history['learning_rates'].append(scheduler.get_last_lr()[0])

        scheduler.step()

        print(f"Epoch {epoch+1}/{num_epochs} — "
              f"Loss: train={avg_train_loss:.4f}, val={avg_val_loss:.4f} | "
              f"F1: train={avg_train_m['f1_score']:.4f}, "
              f"val={avg_val_m['f1_score']:.4f}")

        if avg_val_m['f1_score'] > best_val_f1:
            best_val_f1 = avg_val_m['f1_score']
            print(f"  -> New best val F1: {best_val_f1:.4f}")

        if (epoch + 1) % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    training_time = time.time() - start
    return model, history, training_time


def _average_metrics(metrics_list):
    """Average a list of metric dicts, skipping confusion-matrix counts."""
    avg = {}
    for key in metrics_list[0]:
        if key in ('TP', 'TN', 'FP', 'FN'):
            continue
        avg[key] = np.mean([m[key] for m in metrics_list])
    return avg
