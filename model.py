"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
import torch

def stable_softmax(logits):
    x = torch.as_tensor(logits)
    m = x.amax(dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return (e / e.sum(dim=-1, keepdim=True)).numpy()

# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    # TODO: scale logits by 1 / temperature; if temperature <= 0, return logits unchanged (greedy).
    if temperature <= 0 or temperature == 1.0:
        return logits
    return logits / temperature

# Step 3 - top_k_filter
import numpy as np

def top_k_filter(logits, k):
    """Mask logits outside the top-k per row to -inf."""
    # TODO: keep only the k largest logits along the last axis, set the rest to -inf
    if k >= logits.shape[-1]:
        return logits
    partitioned = np.partition(logits, -k, axis=-1)
    kth_col = partitioned[..., -k, np.newaxis]
    mask = logits < kth_col
    filtered = np.where(mask, -np.inf, logits)
    return filtered

