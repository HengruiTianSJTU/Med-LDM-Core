# SPDX-License-Identifier: Apache-2.0
"""NIfTI geometry-aware preprocessing with explicit MRI/CT normalization."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def _nibabel():
    try:
        import nibabel
    except ImportError as error:
        raise ImportError("Install med-ldm-core[medical] for NIfTI IO") from error
    return nibabel


@dataclass(frozen=True)
class VolumePreprocessor:
    """Canonicalize to RAS, optionally resample, normalize, then center crop/pad.

    ``shape`` and ``spacing`` refer to the three ordered voxel axes. MRI uses
    nonzero foreground percentiles and z-score; CT uses an explicit intensity
    window mapped to [-1,1]. Labels use nearest-neighbor interpolation and retain
    integer values. Affines describe the *processed* grid, including crop/pad.
    """

    shape: tuple[int, int, int] = (64, 64, 64)
    spacing: tuple[float, float, float] | None = None
    normalization: str = "mri"
    ct_window: tuple[float, float] = (-1000.0, 1000.0)
    percentiles: tuple[float, float] = (1.0, 99.0)
    canonical: bool = True

    def __post_init__(self):
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("shape must contain three positive integers")
        if self.normalization not in {"mri", "ct", "none"}:
            raise ValueError("normalization must be mri, ct or none")
        if self.spacing is not None and (len(self.spacing) != 3 or min(self.spacing) <= 0):
            raise ValueError("spacing must contain three positive values")
        if self.ct_window[0] >= self.ct_window[1]:
            raise ValueError("ct_window must increase")
        if not 0 <= self.percentiles[0] < self.percentiles[1] <= 100:
            raise ValueError("Invalid foreground percentiles")

    def __call__(self, image, label=None) -> dict:
        nib = _nibabel()
        original_affine = np.asarray(image.affine).copy()
        original_shape = tuple(image.shape)
        if self.canonical:
            image = nib.as_closest_canonical(image)
            if label is not None:
                label = nib.as_closest_canonical(label)
        if len(image.shape) != 3:
            raise ValueError("Preprocessor expects one 3D modality at a time")
        if self.spacing is not None:
            from nibabel.processing import resample_to_output

            image = resample_to_output(image, voxel_sizes=self.spacing, order=1)
        if label is not None:
            from nibabel.processing import resample_from_to

            if label.shape != image.shape or not np.allclose(label.affine, image.affine):
                label = resample_from_to(label, (image.shape, image.affine), order=0)
        values = image.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite image voxels")
        values = self._normalize(values)
        values, offset = self._crop_pad(values)
        translation = np.eye(4)
        translation[:3, 3] = offset
        affine = np.asarray(image.affine) @ translation
        result = {
            "image": torch.from_numpy(values.copy()).unsqueeze(0),
            "affine": affine,
            "original_affine": original_affine,
            "original_shape": original_shape,
            "spacing": tuple(nib.affines.voxel_sizes(affine)),
        }
        if label is not None:
            labels = np.asarray(label.dataobj)
            if not np.isfinite(labels).all() or not np.allclose(labels, np.rint(labels)):
                raise ValueError("Labels must contain finite integer class IDs")
            labels, _ = self._crop_pad(labels)
            result["label"] = torch.from_numpy(np.rint(labels).astype(np.int64)).unsqueeze(0)
        return result

    def _normalize(self, values):
        if self.normalization == "ct":
            low, high = self.ct_window
            return ((np.clip(values, low, high) - low) / (high - low) * 2 - 1).astype(np.float32)
        if self.normalization == "none":
            return values
        mask = values != 0
        output = np.zeros_like(values)
        if mask.any():
            foreground = values[mask]
            low, high = np.percentile(foreground, self.percentiles)
            foreground = np.clip(foreground, low, high)
            output[mask] = (foreground - foreground.mean()) / max(float(foreground.std()), 1e-6)
        return output

    def _crop_pad(self, values):
        output = np.zeros(self.shape, dtype=values.dtype)
        source_slices, target_slices, offsets = [], [], []
        for source, target in zip(values.shape, self.shape):
            source_start = max(0, (source - target) // 2)
            target_start = max(0, (target - source) // 2)
            length = min(source, target)
            source_slices.append(slice(source_start, source_start + length))
            target_slices.append(slice(target_start, target_start + length))
            offsets.append(source_start - target_start)
        output[tuple(target_slices)] = values[tuple(source_slices)]
        return output, np.asarray(offsets)


def save_nifti(volume: torch.Tensor | np.ndarray, affine: np.ndarray, destination: str | Path):
    """Save a 3D volume or channel-first 4D volume with an explicitly supplied grid."""
    nib = _nibabel()
    array = (
        volume.detach().cpu().numpy() if isinstance(volume, torch.Tensor) else np.asarray(volume)
    )
    if array.ndim == 4:
        array = np.moveaxis(array, 0, -1)
        if array.shape[-1] == 1:
            array = array[..., 0]
    affine = np.asarray(affine)
    if array.ndim not in (3, 4) or affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected 3D or channel-first 4D volume and finite 4x4 affine")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), str(destination))
