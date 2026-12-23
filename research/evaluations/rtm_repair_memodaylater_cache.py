"""Test a prefix-only write by crossing the two institutions' layer 18–20 caches."""

import numpy as np
import torch
from rtm_prefix_cache import inspect, tensors
from rtm_repair_memodaylater_layer import edit


class _ReadComplete(Exception):
    """Stop before any layer above the requested twentieth can affect the probe."""


def _branches(cache):
    # Run the question once for originals A, B, erased, a crossed pair and a
    # restored pair. HF's hybrid reorder copies both KV and linear-attention rows.
    original = tensors(cache)
    rows = torch.tensor([0, 1, 2, 0, 1, 0, 1])
    cache.reorder_cache(rows)
    expanded = tensors(cache)
    if original.keys() != expanded.keys():
        raise ValueError("Cache fields changed during expansion")
    errors = np.zeros(6, dtype=np.float64)
    for key, saved in original.items():
        layer = key[0]
        state = expanded[key]
        if (
            saved.shape[0] != 3
            or state.data_ptr() == saved.data_ptr()
            or not torch.equal(state, saved.index_select(0, rows.to(saved.device)))
        ):
            raise ValueError("Failed to copy independent prefix cache rows")
        if layer >= 20:
            continue
        # Maximum absolute pairwise difference over A, B and erased.
        spread = (saved.amax(dim=0) - saved.amin(dim=0)).amax().item()
        index = max(0, layer - 16)
        errors[index] = max(errors[index], spread)
        if layer >= 17:
            # Exchange the actual saved tensors, then undo the exchange only
            # for the second pair. No question states have been consumed yet.
            state[3:7] = state[[4, 3, 6, 5]]
            if not torch.equal(state[3:5], state[5:7]):
                raise ValueError("Inconsistent cache exchanges")
            state[5:7] = state[[6, 5]]
            if not torch.equal(state[3:7], saved[[1, 0, 0, 1]]):
                raise ValueError("Failed to exchange or restore the cache")
    return errors


@torch.no_grad()
def cache_probe(net, prefix, suffix, apos, bpos, mem, slot):
    """Return final question states and cache diagnostics for one unpadded pair."""
    epos = len(prefix) - 1
    if not suffix or not 0 <= apos < bpos < epos:
        raise ValueError("Expected two report ends, a marker and a later question")
    if not 0 <= slot < mem.relation.shape[1]:
        raise ValueError("Unknown relation slot")
    signs = mem.relation[:, slot]
    if signs.shape != (2,) or signs[0].abs() != 1 or signs[1] != -signs[0]:
        raise ValueError("Expected opposite institutional signs")
    device = signs.device
    layers = net.model.language_model.layers
    a = 0 if signs[0] > 0 else 1
    tenant = torch.tensor([a, 1 - a, -1], device=device)
    row = torch.arange(3, device=device)

    def repeated(value):
        return torch.full_like(row, int(value))

    with edit(
        layers[16],
        row,
        repeated(apos),
        repeated(bpos),
        repeated(epos),
        mem,
        repeated(slot),
        tenant,
    ):
        cache = net(
            input_ids=torch.tensor([prefix] * 3, dtype=torch.long, device=device),
            use_cache=True,
            logits_to_keep=1,
        ).past_key_values
    inspect(cache, len(prefix), "qwen", layers)
    errors = _branches(cache)

    # The edit hook is gone. All seven rows receive exactly the same question,
    # with no token, tenant ID or prediction carried over outside the cache.
    result = []

    def read(module, args):
        result.append(args[0][:, -1].clone())
        raise _ReadComplete

    with layers[20].register_forward_pre_hook(read):
        try:
            net(
                input_ids=torch.tensor([suffix] * 7, dtype=torch.long, device=device),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        except _ReadComplete:
            pass
    if len(result) != 1 or cache.get_seq_length(19) != len(prefix) + len(suffix):
        raise ValueError("Incomplete question continuation through layer 20")
    hidden = result[0]
    if (
        hidden.shape != (7, 1024)
        or hidden.dtype != torch.float32
        or not torch.isfinite(hidden).all()
    ):
        raise ValueError("Unexpected final question states")
    errors[4] = (hidden[3:5] - hidden[[1, 0]]).abs().max().item()
    errors[5] = (hidden[5:7] - hidden[:2]).abs().max().item()
    return hidden[:3].cpu().numpy().copy(), errors
