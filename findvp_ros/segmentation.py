"""Optional class-agnostic scene proposals; DINO chooses the reference target."""
from __future__ import annotations

import numpy as np


def make_mask_provider(backend="sam"):
    if backend == "flat":
        return None  # explicit limited tabletop baseline in rgb_target_detection
    if backend != "sam":
        raise ValueError(f"unsupported mask backend: {backend}")
    import torch
    from transformers import pipeline

    generator = pipeline("mask-generation", model="facebook/sam-vit-base",
                         device=0 if torch.cuda.is_available() else -1)

    def masks(image):
        result = generator(image.convert("RGB"), points_per_batch=32)
        proposals = [np.asarray(mask, dtype=bool) for mask in result["masks"]]
        if not proposals:
            raise RuntimeError("SAM produced no scene masks; cannot identify the target")
        return proposals

    return masks
