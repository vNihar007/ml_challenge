import random
import torch

def mask_tokens(input_ids, attention_mask, mask_token_id, prob=0.15):
    """
    input_ids: Tensor [B, T]
    attention_mask: Tensor [B, T]
    """
    labels = input_ids.clone()

    B, T = input_ids.shape

    for b in range(B):
        for t in range(T):
            if attention_mask[b, t] == 1 and random.random() < prob:
                input_ids[b, t] = mask_token_id
            else:
                labels[b, t] = -100  # ignore loss

    return input_ids, labels
