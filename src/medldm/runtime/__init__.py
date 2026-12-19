# SPDX-License-Identifier: Apache-2.0
"""Execution infrastructure without method-specific training control flow."""

from .distributed import DistributedContext
from .ema import EMA

__all__ = ["DistributedContext", "EMA"]
