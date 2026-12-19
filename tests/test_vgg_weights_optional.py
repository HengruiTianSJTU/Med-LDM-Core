# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from medldm.objectives.perceptual import MultiviewPerceptualLoss


def test_offline_vgg_split_weights_require_complete_features_and_heads(tmp_path):
    lpips = pytest.importorskip("lpips")
    reference = lpips.LPIPS(net="vgg", pnet_rand=True, pretrained=False, verbose=False).eval()
    backbone = {
        "features." + key.split(".", 1)[1]: value
        for key, value in reference.net.state_dict().items()
    }
    heads = {
        f"lin{index}.{key}": value
        for index, layer in enumerate(reference.lins)
        for key, value in layer.state_dict().items()
    }
    first, second = tmp_path / "backbone.pt", tmp_path / "calibration.pt"
    torch.save(backbone, first)
    torch.save(heads, second)
    loaded = MultiviewPerceptualLoss.from_vgg_weights(first, second)
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(loaded.distance_model.state_dict()[key], value, rtol=0, atol=0)
    heads.pop(next(iter(heads)))
    torch.save(heads, second)
    with pytest.raises(RuntimeError, match="Incomplete LPIPS calibration"):
        MultiviewPerceptualLoss.from_vgg_weights(first, second)
    backbone.pop(next(iter(backbone)))
    torch.save(backbone, first)
    with pytest.raises(RuntimeError, match="Incomplete VGG16 backbone"):
        MultiviewPerceptualLoss.from_vgg_weights(first, second)
