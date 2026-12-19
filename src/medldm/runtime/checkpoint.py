# SPDX-License-Identifier: Apache-2.0
"""Atomic training checkpoints, with collective per-rank RNG capture.

Every rank must call save/load in the same order. Checkpointing is supported at
completed training-step boundaries; dataloader cursor state belongs to the caller.
Only rank zero writes. Loading uses PyTorch's weights-only unpickler.
"""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from checkpoint")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(path: str | Path, system, *, progress: dict | None = None):
    """Save system state and arbitrary primitive-valued caller progress."""
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    states = [None] * world
    if distributed:
        dist.all_gather_object(states, _rng_state())
    else:
        states[0] = _rng_state()
    error = [None]
    if rank == 0:
        temporary = None
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix="checkpoint-", suffix=".pt", delete=False
            ) as handle:
                temporary = handle.name
            torch.save(
                {
                    "format_version": 1,
                    "world_size": world,
                    "system": system.state_dict(),
                    "rng": states,
                    "progress": progress or {},
                },
                temporary,
            )
            os.replace(temporary, path)
        except Exception as failure:
            error[0] = str(failure)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
    if distributed:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f"Checkpoint save failed: {error[0]}")


def load_checkpoint(path: str | Path, system, *, restore_rng: bool = True) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if state.get("format_version") != 1 or state["world_size"] != world:
        raise ValueError(
            "Checkpoint format or world size mismatch; use inference export for new topology"
        )
    system.load_state_dict(state["system"])
    if restore_rng:
        _restore_rng(state["rng"][rank])
    return state["progress"]
