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

