"""
Main pipeline: data preparation → training → evaluation → visualization.

Usage:
    python main.py
"""

import gc
import os
import pickle
import warnings

import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from config import (
    DEVICE, OUTPUT_FOLDER, NUM_BANDS, PATCH_SIZE, BATCH_SIZE,
    NUM_EPOCHS, create_output_dirs
)
from dataset import PatchExtractor, MarineDebrisDataset
from model import UNet128, count_parameters
from train import train_model
from evaluate import evaluate_model
from visualize import (
    plot_training_metrics, plot_confusion_matrices,
    plot_roc_pr_curves, plot_metric_comparisons, plot_predictions
)
from report import save_metrics_csv, generate_report

warnings.filterwarnings('ignore')


def main():
    create_output_dirs()

    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ------------------------------------------------------------------
    # 1. Data preparation
    # ------------------------------------------------------------------
    print("\n--- Step 1: Patch extraction ---")
    extractor = PatchExtractor()
    extractor.extract_16x16_patches(target_debris=3000, min_debris_pixels=5)
    X, y = extractor.create_128x128_dataset()

    # Compute positive-class weight for loss function
    all_patches = extractor.debris_patches + extractor.non_debris_patches
    n_debris = sum(1 for p in all_patches if p['md_pixels'] > 0)
    class_weight = len(all_patches) / (2 * n_debris) if n_debris > 0 else 1.0

    del extractor
    gc.collect()

    # ------------------------------------------------------------------
    # 2. Train / validation / test split (60 / 20 / 20)
    # ------------------------------------------------------------------
    print("\n--- Step 2: Dataset splitting (60/20/20) ---")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=42, shuffle=True)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, shuffle=True)

    print(f"  Train:      {X_train.shape[0]}")
    print(f"  Validation: {X_val.shape[0]}")
    print(f"  Test:       {X_test.shape[0]}")

    train_ds = MarineDebrisDataset(X_train, y_train, augment=True)
    val_ds   = MarineDebrisDataset(X_val,   y_val,   augment=False)
    test_ds  = MarineDebrisDataset(X_test,  y_test,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    del X, y, X_temp, y_temp
    gc.collect()

    # ------------------------------------------------------------------
    # 3. Model
    # ------------------------------------------------------------------
    print("\n--- Step 3: Model ---")
    model = UNet128(input_channels=NUM_BANDS, output_channels=1).to(DEVICE)
    n_params = count_parameters(model)
    print(f"  U-Net parameters: {n_params:,} (~{n_params/1e6:.2f}M)")

    # ------------------------------------------------------------------
    # 4. Training
    # ------------------------------------------------------------------
    print("\n--- Step 4: Training ---")
    model, history, train_time = train_model(
        model, train_loader, val_loader, DEVICE, NUM_EPOCHS, class_weight)

    # ------------------------------------------------------------------
    # 5. Evaluation
    # ------------------------------------------------------------------
    print("\n--- Step 5: Evaluation ---")
    results = {}
    results['train']      = evaluate_model(model, train_loader, DEVICE, 'train')
    results['validation'] = evaluate_model(model, val_loader,   DEVICE, 'validation')
    results['test']       = evaluate_model(model, test_loader,  DEVICE, 'test')

    tm = results['test']['metrics']
    print(f"\nTest set results:")
    print(f"  Accuracy:  {tm['accuracy']:.6f}")
    print(f"  Precision: {tm['precision']:.6f}")
    print(f"  Recall:    {tm['recall']:.6f}")
    print(f"  F1-Score:  {tm['f1_score']:.6f}")
    print(f"  IoU:       {tm['iou']:.6f}")
    print(f"  Dice:      {tm['dice']:.6f}")

    # ------------------------------------------------------------------
    # 6. Plots
    # ------------------------------------------------------------------
    print("\n--- Step 6: Visualization ---")
    plot_training_metrics(history)
    plot_confusion_matrices(results)
    plot_roc_pr_curves(results)
    plot_metric_comparisons(results)
    plot_predictions(model, test_ds, DEVICE, num_samples=20)

    # ------------------------------------------------------------------
    # 7. Reports and model checkpoint
    # ------------------------------------------------------------------
    print("\n--- Step 7: Reports & checkpoint ---")
    save_metrics_csv(results, history)
    generate_report(results, history, train_time, n_params)

    # Save model
    model_path = os.path.join(OUTPUT_FOLDER, "model", "unet_128x128.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'patch_size': PATCH_SIZE,
            'input_channels': NUM_BANDS,
            'output_channels': 1,
            'batch_size': BATCH_SIZE,
            'num_epochs': NUM_EPOCHS,
            'params': n_params,
        },
        'test_metrics': tm,
        'training_time': train_time,
    }, model_path)
    print(f"Saved: {model_path}")

    # Save results (excluding large arrays)
    results_path = os.path.join(OUTPUT_FOLDER, "results.pkl")
    save_results = {
        k: {kk: vv for kk, vv in v.items()
            if kk not in ('predictions', 'targets', 'probabilities')}
        for k, v in results.items()
    }
    with open(results_path, 'wb') as f:
        pickle.dump({
            'history': history,
            'results': save_results,
            'training_time': train_time,
            'model_params': n_params,
        }, f)
    print(f"Saved: {results_path}")

    print("\nDone. All outputs in:", OUTPUT_FOLDER)
    return model, results, history


if __name__ == "__main__":
    main()
