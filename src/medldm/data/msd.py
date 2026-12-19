# SPDX-License-Identifier: Apache-2.0
"""Medical Segmentation Decathlon manifest loading without implicit resampling."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .volume import VolumePreprocessor, _nibabel


def split_cases(
    records: list[dict],
    validation_fraction: float = 0.2,
    seed: int = 42,
    group_key: str = "case_id",
) -> tuple[list[dict], list[dict]]:
    """Deterministic group split; repeated scans require an explicit patient key."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    groups = sorted({str(record[group_key]) for record in records})
    if len(groups) < 2:
        raise ValueError("At least two groups are required for a disjoint split")
    np.random.default_rng(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    validation = set(groups[:count])
    return (
        [r for r in records if str(r[group_key]) not in validation],
        [r for r in records if str(r[group_key]) in validation],
    )


class MSDDataset(Dataset):
    """Load an extracted MSD task with its original ``dataset.json``.

    Supports one 3D NIfTI, a 4D NIfTI with modalities in the final axis, or an
    explicit list of 3D modality paths. The manifest's training list is *not*
    automatically partitioned. Use ``split_cases`` and persist the chosen IDs.
    Case IDs are not assumed to identify patients across longitudinal datasets.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "training",
        transform: VolumePreprocessor | None = None,
        load_labels: bool = False,
        records: list[dict] | None = None,
    ):
        if split not in {"training", "test"}:
            raise ValueError("MSD split must be training or test")
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / "dataset.json").read_text())
        self.transform = transform or VolumePreprocessor()
        self.load_labels = load_labels
        self.records = []
        for item in self.manifest.get(split, []) if records is None else records:
            record = dict(item) if isinstance(item, dict) else {"image": item}
            path = record["image"][0] if isinstance(record["image"], list) else record["image"]
            record.setdefault(
                "case_id", Path(path).name.removesuffix(".nii.gz").removesuffix(".nii")
            )
            self.records.append(record)
        if not self.records:
            raise ValueError(f"No cases found in split {split}")

    def _path(self, value: str) -> Path:
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("MSD paths must stay within the dataset root")
        return path

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        nib = _nibabel()
        record = self.records[index]
        try:
            paths = record["image"] if isinstance(record["image"], list) else [record["image"]]
            images = []
            for path in paths:
                image = nib.load(str(self._path(path)))
                if len(image.shape) == 4:
                    images.extend(
                        nib.Nifti1Image(np.asarray(image.dataobj[..., channel]), image.affine)
                        for channel in range(image.shape[-1])
                    )
                elif len(image.shape) == 3:
                    images.append(image)
                else:
                    raise ValueError("Only 3D and modality-last 4D images are supported")
            reference = images[0]
            if any(
                im.shape != reference.shape or not np.allclose(im.affine, reference.affine)
                for im in images
            ):
                raise ValueError("Modalities must share a voxel grid")
            label = None
            if self.load_labels:
                if "label" not in record:
                    raise ValueError("Requested labels but case has no label path")
                label = nib.load(str(self._path(record["label"])))
            transformed = [
                self.transform(image, label if i == 0 else None) for i, image in enumerate(images)
            ]
            result = transformed[0]
            result["image"] = torch.cat([item["image"] for item in transformed], dim=0)
            result["case_id"] = record["case_id"]
            return result
        except Exception as error:
            raise RuntimeError(f"Failed to load MSD case {record['case_id']}: {error}") from error


def collate_volumes(batch: list[dict]) -> dict:
    """Stack tensors, retain per-case geometry as metadata rather than flattening it."""
    output = {"image": torch.stack([item["image"] for item in batch])}
    if any("label" in item for item in batch):
        if not all("label" in item for item in batch):
            raise ValueError("Cannot mix labeled and unlabeled cases in one batch")
        output["label"] = torch.stack([item["label"] for item in batch])
    output["metadata"] = [
        {k: v for k, v in item.items() if k not in {"image", "label"}} for item in batch
    ]
    return output
