"""Load the CC-OPD student/teacher as a causal LM, whether the release is a plain decoder or a composite (Ministral 3)."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

# Composite releases whose config has no causal-LM mapping: they load whole through the image-text class, and a
# text-only forward (input_ids alone) never reaches the vision tower.
_IMAGE_TEXT_MODEL_TYPES = frozenset({"mistral3"})


def load_lm(name_or_path: str, dtype: torch.dtype):
    model_type = AutoConfig.from_pretrained(name_or_path).model_type
    loader = AutoModelForImageTextToText if model_type in _IMAGE_TEXT_MODEL_TYPES else AutoModelForCausalLM
    return loader.from_pretrained(name_or_path, torch_dtype=dtype)
