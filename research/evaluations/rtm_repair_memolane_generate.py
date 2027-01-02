"""Greedy continuation with one earlier residual intervention per full forward."""

import numpy as np
import rtm_repair_memolane_layer as layer
import torch


def decode(net, tok, x, block=None, positions=None, values=None, limit=20):
    """Keep complete generated tokens, including EOS in IDs but not in text."""
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.long
        or x.ndim != 2
        or not x.numel()
        or type(limit) is not int
        or limit <= 0
    ):
        raise ValueError(
            "Expected a nonempty long token batch and positive token limit"
        )
    batch = x.shape[0]
    generated = np.full((batch, limit), -1, dtype=np.int64)
    length = np.zeros(batch, dtype=np.int64)
    suffix = [""] * batch
    active = np.ones(batch, dtype=bool)
    eos = tok.eos_token_id
    if not isinstance(eos, (tuple, list, set)):
        eos = (eos,)

    for step in range(limit):
        scores = layer.logits(net, x, block, positions, values)
        if step == 0:
            first_logits = scores.float().cpu().numpy().copy()
        ids = scores.argmax(dim=-1)
        for row, token in enumerate(ids.tolist()):
            if not active[row]:
                continue
            generated[row, step] = token
            length[row] = step + 1
            if token in eos:
                active[row] = False
                continue
            # Re-decode the entire suffix for split braces and multi-token text.
            suffix[row] = tok.decode(
                generated[row, : step + 1].tolist(),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if "}}}" in suffix[row]:
                active[row] = False
        if not active.any() or step + 1 == limit:
            break
        x = torch.cat((x, ids[:, None]), dim=1)

    return {
        "suffix": np.asarray(suffix, dtype=str),
        "generated": generated,
        "length": length,
        "first": generated[:, 0].copy(),
        "logits": first_logits,
    }
