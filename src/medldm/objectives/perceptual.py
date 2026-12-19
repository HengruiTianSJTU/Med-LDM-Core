# SPDX-License-Identifier: Apache-2.0
"""Optional validated LPIPS with bounded multiview slice evaluation."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class MultiviewPerceptualLoss(nn.Module):
    """Evaluate a frozen 2D distance model on three orthogonal volume views.

    By default selects a bounded number of slices per axis. ``slices_per_axis=None``
    evaluates every slice. Chunk activations can be recomputed during backward to
    bound memory. Different view sizes are evaluated separately without resizing.
    Input must have one or three channels and use the distance model's expected
    intensity range (normally [-1,1] for LPIPS). MRI z-scores need an explicit range
    adapter at the application boundary.
    """

    def __init__(
        self,
        distance_model: nn.Module,
        slices_per_axis: int | None = 4,
        chunk_size: int = 16,
        recompute: bool = True,
    ):
        super().__init__()
        if slices_per_axis is not None and slices_per_axis < 1 or chunk_size < 1:
            raise ValueError("Slice and chunk counts must be positive")
        self.distance_model = distance_model.eval().requires_grad_(False)
        self.config = {
            "distance_class": type(distance_model).__qualname__,
            "slices_per_axis": slices_per_axis,
            "chunk_size": chunk_size,
            "recompute": recompute,
        }
        self.slices_per_axis, self.chunk_size, self.recompute = (
            slices_per_axis,
            chunk_size,
            recompute,
        )

    @classmethod
    def lpips(cls, *, weights_path=None, net="vgg", allow_download=False, **kwargs):
        """Use the reference LPIPS package; require explicit download authorization.

        With ``allow_download=False`` an explicit *complete* distance-model state
        dict is required. This avoids accepting learned linear heads with an
        accidentally uninitialized VGG backbone.
        """
        try:
            import lpips
        except ImportError as error:
            raise ImportError("Install med-ldm-core[perceptual] to use LPIPS") from error
        if weights_path is None and not allow_download:
            raise ValueError(
                "Supply a complete LPIPS state dict or explicitly set allow_download=True"
            )
        if weights_path is not None:
            distance = lpips.LPIPS(net=net, pnet_rand=True, pretrained=False, verbose=False)
            distance.load_state_dict(
                torch.load(weights_path, map_location="cpu", weights_only=True), strict=True
            )
        else:
            distance = lpips.LPIPS(net=net, verbose=False)
        return cls(distance, **kwargs)

    @classmethod
    def from_vgg_weights(cls, backbone_weights, calibration_weights, **kwargs):
        """Load torchvision VGG16 features plus standard LPIPS calibration heads.

        Both files are explicit local inputs. Every feature tensor and every
        calibrated head is required. Classifier weights in torchvision checkpoints
        are unused by perceptual evaluation. No cache mutation or download occurs.
        """
        try:
            import lpips
        except ImportError as error:
            raise ImportError("Install med-ldm-core[perceptual] to use LPIPS") from error
        distance = lpips.LPIPS(net="vgg", pnet_rand=True, pretrained=False, verbose=False)
        backbone = torch.load(backbone_weights, map_location="cpu", weights_only=True)
        calibration = torch.load(calibration_weights, map_location="cpu", weights_only=True)
        mapped = {}
        for key in distance.net.state_dict():
            source_key = "features." + key.split(".", 1)[1]
            if source_key not in backbone:
                raise RuntimeError(f"Incomplete VGG16 backbone: missing {source_key}")
            mapped[key] = backbone[source_key]
        distance.net.load_state_dict(mapped, strict=True)
        for index, layer in enumerate(distance.lins):
            state = {}
            for key in layer.state_dict():
                source_key = f"lin{index}.{key}"
                if source_key not in calibration:
                    raise RuntimeError(f"Incomplete LPIPS calibration: missing {source_key}")
                state[key] = calibration[source_key]
            layer.load_state_dict(state, strict=True)
        return cls(distance, **kwargs)

    def train(self, mode=True):
        super().train(False)
        return self

    def get_extra_state(self):
        return self.config

    def set_extra_state(self, state):
        if state != self.config:
            raise ValueError("Perceptual slice policy differs from checkpoint")

    def forward(self, real, reconstruction):
        if real.shape != reconstruction.shape or real.ndim != 5 or real.shape[1] not in (1, 3):
            raise ValueError("Expected matching [B,1|3,D,H,W] tensors")
        total = real.new_zeros((), dtype=torch.float32)
        count = 0
        for axis in (2, 3, 4):
            length = real.shape[axis]
            number = min(length, self.slices_per_axis or length)
            indices = torch.linspace(0, length - 1, number, device=real.device).long()
            first = real.index_select(axis, indices).movedim(axis, 1).flatten(0, 1)
            second = reconstruction.index_select(axis, indices).movedim(axis, 1).flatten(0, 1)
            if real.shape[1] == 1:
                first, second = first.expand(-1, 3, -1, -1), second.expand(-1, 3, -1, -1)
            for start in range(0, first.shape[0], self.chunk_size):
                x, y = (
                    first[start : start + self.chunk_size],
                    second[start : start + self.chunk_size],
                )
                if self.recompute and torch.is_grad_enabled() and y.requires_grad:
                    distances = checkpoint(self.distance_model, x, y, use_reentrant=False)
                else:
                    distances = self.distance_model(x, y)
                per_sample = distances.float().reshape(x.shape[0], -1).mean(dim=1)
                total = total + per_sample.sum()
                count += x.shape[0]
        return total / count
