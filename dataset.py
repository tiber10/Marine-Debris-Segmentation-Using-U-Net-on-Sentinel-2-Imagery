"""
Patch extraction and PyTorch dataset for marine debris segmentation.
"""

import os
import gc
import glob
import random
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from config import (
    DATASET_PATH, CACHE_FOLDER, ORIGINAL_PATCH_SIZE, SMALL_PATCH_SIZE,
    SLIDING_WINDOW_STRIDE, NUM_BANDS, PATCH_SIZE, MARINE_DEBRIS_CLASS,
    DEBRIS_TO_NON_DEBRIS_RATIO
)
from utils import read_tiff, normalize_patch, upscale_patch


class PatchExtractor:
    """Extract 16x16 patches from TIFF files and upscale to 128x128."""

    def __init__(self):
        self.debris_patches = []
        self.non_debris_patches = []

    def extract_16x16_patches(self, target_debris=3000, min_debris_pixels=5):
        """Extract 16x16 patches using a sliding window.

        Returns:
            Total number of extracted patches.
        """
        cache_file = os.path.join(CACHE_FOLDER, "patches_16x16.pkl")

        if os.path.exists(cache_file):
            print("Loading cached 16x16 patches...")
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            self.debris_patches = data['debris']
            self.non_debris_patches = data['non_debris']
            print(f"  Debris: {len(self.debris_patches)}, "
                  f"Non-debris: {len(self.non_debris_patches)}")
            return len(self.debris_patches) + len(self.non_debris_patches)

        target_non_debris = target_debris // DEBRIS_TO_NON_DEBRIS_RATIO

        marida = glob.glob(os.path.join(DATASET_PATH, "marida_patch_*_cl.tif"))
        mados = glob.glob(os.path.join(DATASET_PATH, "mados_patch_*_cl.tif"))
        cl_files = sorted(marida + mados)

        debris_cands, non_debris_cands = [], []

        for cl_file in tqdm(cl_files, desc="Scanning patches"):
            classification = read_tiff(cl_file)
            if classification is None:
                continue

            spectral_file = cl_file.replace("_cl.tif", ".tif")
            if not os.path.exists(spectral_file):
                continue

            spectral = read_tiff(spectral_file)
            if spectral is None or spectral.shape[-1] != NUM_BANDS:
                continue
            if spectral.shape[:2] != (ORIGINAL_PATCH_SIZE, ORIGINAL_PATCH_SIZE):
                continue

            d, nd = self._sliding_window(spectral, classification,
                                         spectral_file, min_debris_pixels)
            debris_cands.extend(d)
            non_debris_cands.extend(nd)
            del spectral, classification

            if (len(debris_cands) >= target_debris * 2 and
                    len(non_debris_cands) >= target_non_debris * 2):
                break

        # Select top debris patches by debris-pixel count
        debris_cands.sort(key=lambda x: x['md_pixels'], reverse=True)
        self.debris_patches = debris_cands[:target_debris]

        random.shuffle(non_debris_cands)
        self.non_debris_patches = non_debris_cands[:target_non_debris]

        with open(cache_file, 'wb') as f:
            pickle.dump({'debris': self.debris_patches,
                         'non_debris': self.non_debris_patches}, f)

        del debris_cands, non_debris_cands
        gc.collect()
        return len(self.debris_patches) + len(self.non_debris_patches)

    def _sliding_window(self, spectral, classification, filename,
                        min_debris_pixels):
        """Extract patches from a single image pair."""
        debris, non_debris = [], []
        for i in range(0, ORIGINAL_PATCH_SIZE - SMALL_PATCH_SIZE + 1,
                       SLIDING_WINDOW_STRIDE):
            for j in range(0, ORIGINAL_PATCH_SIZE - SMALL_PATCH_SIZE + 1,
                           SLIDING_WINDOW_STRIDE):
                spec = spectral[i:i+SMALL_PATCH_SIZE,
                                j:j+SMALL_PATCH_SIZE, :]
                cls = classification[i:i+SMALL_PATCH_SIZE,
                                     j:j+SMALL_PATCH_SIZE]
                md_px = np.sum(cls == MARINE_DEBRIS_CLASS)
                info = {
                    'spectral': normalize_patch(spec),
                    'label': (cls == MARINE_DEBRIS_CLASS).astype(np.float32),
                    'md_pixels': md_px,
                    'filename': filename,
                    'position': (i, j),
                }
                if md_px >= min_debris_pixels:
                    debris.append(info)
                elif md_px == 0:
                    non_debris.append(info)
        return debris, non_debris

    def create_128x128_dataset(self):
        """Upscale all 16x16 patches to 128x128.

        Returns:
            X: array of shape (N, 128, 128, 11)
            y: array of shape (N, 128, 128)
        """
        cache_file = os.path.join(CACHE_FOLDER, "dataset_128x128.npz")

        if os.path.exists(cache_file):
            print("Loading cached 128x128 dataset...")
            data = np.load(cache_file)
            return data['X'], data['y']

        print("Upscaling patches to 128x128...")
        all_patches = self.debris_patches + self.non_debris_patches
        X, y = [], []

        for p in tqdm(all_patches, desc="Upscaling"):
            X.append(upscale_patch(p['spectral'], PATCH_SIZE, 'bicubic'))
            label = np.expand_dims(p['label'], axis=-1)
            y.append(upscale_patch(label, PATCH_SIZE, 'nearest').squeeze())

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        np.savez_compressed(cache_file, X=X, y=y)
        gc.collect()
        return X, y


class MarineDebrisDataset(Dataset):
    """PyTorch dataset with optional geometric augmentation."""

    def __init__(self, patches, labels, augment=False):
        self.patches = patches
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = self.patches[idx].copy()
        label = self.labels[idx].copy()

        if self.augment and random.random() > 0.5:
            if random.random() > 0.5:
                patch = np.flip(patch, axis=0).copy()
                label = np.flip(label, axis=0).copy()
            if random.random() > 0.5:
                patch = np.flip(patch, axis=1).copy()
                label = np.flip(label, axis=1).copy()
            k = random.randint(0, 3)
            if k > 0:
                patch = np.rot90(patch, k=k, axes=(0, 1)).copy()
                label = np.rot90(label, k=k, axes=(0, 1)).copy()

        patch_t = torch.from_numpy(patch).permute(2, 0, 1).float()
        label_t = torch.from_numpy(label).unsqueeze(0).float()
        return patch_t, label_t
