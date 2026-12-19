# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
import torch

from medldm.data import MSDDataset, VolumePreprocessor, collate_volumes, save_nifti, split_cases

nib = pytest.importorskip("nibabel")


def test_crop_pad_affine_world_coordinates():
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    image = nib.Nifti1Image(np.ones((10, 6, 8), dtype=np.float32), affine)
    result = VolumePreprocessor((6, 10, 8), normalization="none")(image)
    np.testing.assert_allclose(result["affine"] @ [0, 2, 0, 1], affine @ [2, 0, 0, 1])
    assert result["image"].shape == (1, 6, 10, 8)
    assert result["image"][0, :, :2].sum() == 0


def test_msd_multimodal_labels_and_nifti_roundtrip(tmp_path):
    values = np.random.default_rng(3).normal(size=(8, 9, 10, 2)).astype(np.float32)
    label = (values[..., 0] > 0).astype(np.int16) * 3
    affine = np.diag([-1.5, 2.0, 3.0, 1.0])
    nib.save(nib.Nifti1Image(values, affine), tmp_path / "case.nii.gz")
    nib.save(nib.Nifti1Image(label, affine), tmp_path / "label.nii.gz")
    (tmp_path / "dataset.json").write_text(
        json.dumps({"training": [{"image": "./case.nii.gz", "label": "label.nii.gz"}]})
    )
    dataset = MSDDataset(
        tmp_path, load_labels=True, transform=VolumePreprocessor((8, 8, 8), spacing=(2.0, 2.0, 2.0))
    )
    case = dataset[0]
    assert case["image"].shape == (2, 8, 8, 8)
    assert set(case["label"].unique().tolist()) <= {0, 3}
    batch = collate_volumes([case, case])
    assert batch["image"].shape == (2, 2, 8, 8, 8)
    save_nifti(case["image"], case["affine"], tmp_path / "saved.nii.gz")
    output = nib.load(tmp_path / "saved.nii.gz")
    np.testing.assert_allclose(output.affine, case["affine"])
    np.testing.assert_allclose(output.get_fdata(), np.moveaxis(case["image"].numpy(), 0, -1))


def test_case_split_is_disjoint_and_deterministic():
    records = [{"case_id": str(i), "patient": str(i // 2)} for i in range(20)]
    train, val = split_cases(records, group_key="patient")
    assert not ({x["patient"] for x in train} & {x["patient"] for x in val})
    assert (train, val) == split_cases(records, group_key="patient")


def test_ct_normalization_preserves_negative_intensities():
    values = np.array([-2000.0, -500.0, 0.0, 1000.0], dtype=np.float32).reshape(1, 2, 2)
    result = VolumePreprocessor((1, 2, 2), normalization="ct", ct_window=(-1000.0, 1000.0))(
        nib.Nifti1Image(values, np.eye(4))
    )
    torch.testing.assert_close(result["image"].flatten(), torch.tensor([-1.0, -0.5, 0.0, 1.0]))


def test_corrupt_case_fails_without_substitution(tmp_path):
    (tmp_path / "dataset.json").write_text(json.dumps({"training": [{"image": "missing.nii.gz"}]}))
    with pytest.raises(RuntimeError, match="missing"):
        MSDDataset(tmp_path)[0]
