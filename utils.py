"""
Utility functions: TIFF I/O, normalization, and upscaling.
"""

import numpy as np
import torch
import torch.nn.functional as F

try:
    import rasterio
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False

try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
except ImportError:
    GDAL_AVAILABLE = False


def read_tiff(file_path):
    """Read a TIFF file and return its contents as a numpy array."""
    try:
        if RASTERIO_AVAILABLE:
            with rasterio.open(file_path) as src:
                if src.count == 1:
                    return src.read(1)
                else:
                    return src.read().transpose(1, 2, 0)
        elif GDAL_AVAILABLE:
            dataset = gdal.Open(file_path)
            if dataset.RasterCount == 1:
                return dataset.ReadAsArray()
            else:
                bands = [dataset.GetRasterBand(i).ReadAsArray()
                         for i in range(1, dataset.RasterCount + 1)]
                return np.stack(bands, axis=-1)
        else:
            raise ImportError("Neither rasterio nor GDAL is available.")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None


def normalize_patch(patch):
    """Per-band min-max normalization to [0, 1]."""
    patch = patch.astype(np.float32)
    normalized = np.zeros_like(patch)

    for i in range(patch.shape[-1]):
        band = patch[:, :, i]
        min_val, max_val = band.min(), band.max()
        if max_val > min_val:
            normalized[:, :, i] = (band - min_val) / (max_val - min_val)

    return np.clip(normalized, 0.0, 1.0)


def upscale_patch(patch, target_size, method='bicubic'):
    """Upscale a patch to target_size using interpolation.

    Args:
        patch: numpy array of shape (H, W, C).
        target_size: output spatial dimension.
        method: 'bicubic', 'bilinear', or 'nearest'.

    Returns:
        Upscaled numpy array of shape (target_size, target_size, C).
    """
    tensor = torch.from_numpy(patch).float().permute(2, 0, 1).unsqueeze(0)

    mode = method if method in ('bicubic', 'bilinear', 'nearest') else 'bicubic'
    align = False if mode != 'nearest' else None

    upscaled = F.interpolate(tensor, size=(target_size, target_size),
                             mode=mode, align_corners=align)

    return upscaled.squeeze(0).permute(1, 2, 0).numpy()
