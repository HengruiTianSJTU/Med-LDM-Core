# SPDX-License-Identifier: Apache-2.0
"""Versioned local inference exports. No dynamic code loading or network IO."""

import json
from pathlib import Path

from safetensors.torch import load_file, save_file
from torch import nn

FORMAT_VERSION = 1


class ModelSerializationMixin:
    """Subclasses provide a JSON-compatible ``config`` and accept it as kwargs."""

    config: dict

    def save_pretrained(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": FORMAT_VERSION,
            "class_name": type(self).__name__,
            "config": self.config,
        }
        # clone also supports models whose state tensors share storage
        weights = {k: v.detach().cpu().contiguous().clone() for k, v in self.state_dict().items()}
        save_file(weights, str(directory / "model.safetensors"))
        (directory / "config.json").write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device="cpu", dtype=None):
        directory = Path(directory)
        payload = json.loads((directory / "config.json").read_text())
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported model format version")
        if payload.get("class_name") != cls.__name__:
            raise ValueError(f"Export is not a {cls.__name__}")
        model = cls(**payload["config"])
        model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
        return model.to(device=device, dtype=dtype).eval()


def unwrap(model: nn.Module) -> nn.Module:
    """Unwrap DDP only; arbitrary attributes named module are not assumed wrappers."""
    from torch.nn.parallel import DistributedDataParallel

    return model.module if isinstance(model, DistributedDataParallel) else model
