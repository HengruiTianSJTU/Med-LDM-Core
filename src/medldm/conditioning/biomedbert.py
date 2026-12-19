# SPDX-License-Identifier: Apache-2.0
"""Optional Hugging Face biomedical text adapter with explicit padding semantics."""

import torch
from torch import nn

from medldm.contracts import Conditioning


class BiomedBERTEncoder(nn.Module):
    """Wrap any BERT-compatible tokenizer/model pair, including local BiomedBERT.

    Frozen encoders stay in eval mode even inside a training parent. Set
    ``frozen=False`` for joint optimization; callers then own distributed wrapping.
    """

    def __init__(self, tokenizer, model: nn.Module, *, max_length: int = 128, frozen: bool = True):
        super().__init__()
        if not 1 <= max_length <= model.config.max_position_embeddings:
            raise ValueError("max_length exceeds encoder position capacity")
        self.tokenizer, self.model = tokenizer, model
        self.max_length, self.frozen = max_length, frozen
        self.context_dim = model.config.hidden_size
        if frozen:
            self.model.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, name_or_path, *, local_files_only=False, max_length=128, frozen=True):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise ImportError("Install med-ldm-core[text] for BiomedBERT") from error
        tokenizer = AutoTokenizer.from_pretrained(name_or_path, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(name_or_path, local_files_only=local_files_only)
        return cls(tokenizer, model, max_length=max_length, frozen=frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, texts: list[str]) -> Conditioning:
        if not texts or not all(isinstance(text, str) for text in texts):
            raise ValueError("Provide a nonempty list of text strings")
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        device = next(self.model.parameters()).device
        inputs = {name: value.to(device) for name, value in inputs.items()}
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            output = self.model(**inputs).last_hidden_state
        return Conditioning(output, inputs["attention_mask"].bool())

    def save_pretrained(self, directory):
        self.tokenizer.save_pretrained(directory)
        self.model.save_pretrained(directory, safe_serialization=True)
