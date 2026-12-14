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

# Step 4 - top_p_filter
import torch
def top_p_filter(logits, p):
    # TODO: keep smallest set of tokens whose cumulative prob >= p, mask the rest to -inf.
    probs = torch.as_tensor(stable_softmax(logits))
    logits_t = torch.as_tensor(logits)

    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    sorted_keep = cum_probs < p
    sorted_keep[..., 1:] = sorted_keep[..., :-1].clone()
    sorted_keep[..., 0] = True

    keep_mask = torch.zeros_like(sorted_keep)
    keep_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_keep)

    return torch.where(keep_mask, logits_t, float("-inf"))

# Step 5 - sample_from_probs
def sample_from_probs(probs, rng):
    # TODO: draw a single token id from the categorical distribution probs using rng
    return int(rng.choice(len(probs), p=probs))

# Step 6 - greedy_select
def greedy_select(logits):
    # TODO: return the index of the maximum logit (ties -> lowest index).
    return np.argmax(logits)

# Step 7 - build_vocab
def build_vocab(corpus, special_tokens):
    # TODO: build a character-level vocab; specials get the lowest ids, then sorted unique chars.

    id_to_token = list(special_tokens)
    
    unique_chars = set()
    for s in corpus:
      unique_chars.update(s)

    for char in sorted(unique_chars):
        id_to_token.append(char)

    token_to_id = {token: i for i, token in enumerate(id_to_token)}

    return {"token_to_id": token_to_id, "id_to_token": id_to_token}

# Step 8 - encode_prompt
def encode_prompt(text, vocab, add_bos=True):
    # TODO: encode text into token ids using vocab, optionally prepending <bos>.

    ep = []
    token_to_id = vocab['token_to_id']
    bos = token_to_id['<bos>']
    unk = token_to_id['<unk>']
 
    if add_bos:
        ep.append(bos)

    for char in text:
        ep.append(token_to_id.get(char, unk))
        
    return ep

# Step 9 - decode_tokens
def decode_tokens(token_ids, vocab, skip_special=True):
    # TODO: convert token ids back into a string using vocab['id_to_token'], optionally skipping specials.
    id_to_token = vocab['id_to_token']

    d_str = []

    for i in token_ids:
        curr = id_to_token[i]
        if skip_special and curr.startswith('<') and curr.endswith('>'):
            continue
        d_str.append(curr)
    
    return "".join(d_str)

# Step 10 - embed_tokens
import numpy as np

def embed_tokens(token_ids, embedding_matrix):
    # TODO: return the (T, D) embedding rows for each token id in token_ids
    return embedding_matrix[token_ids]

# Step 11 - linear_projection
def linear_projection(x, weight, bias=None):
    x = torch.from_numpy(x)
    weight = torch.from_numpy(weight)

    y = x @ weight

    if bias is not None:
        y = y + torch.from_numpy(bias)

    return y.numpy()

