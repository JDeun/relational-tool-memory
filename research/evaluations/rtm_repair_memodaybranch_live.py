"""Write only an observed source's earlier representation before attention."""

from contextlib import ExitStack
from copy import deepcopy
from time import perf_counter

import numpy as np
import rtm_repair_memodaybranch_text as text
import torch
from rtm_prefix_cache import inspect, tensors
from rtm_repair_memodaypair_run import clock


def prefills(tok, i, choice, arms, prompts=text):
    blank, donors, dest = prompts.prefix(tok, i)
    explicit = [prompts.prefix(tok, i, b)[0] for b in range(2)]
    if any(
        v[:-1] != blank[:-1] or v[-1] != blank[donors[b]]
        for b, v in enumerate(explicit)
    ):
        raise ValueError("Unmatched input")
    # 5 and 6 are independent complete rebuilds from contradicted/restored evidence.
    bits = (None, 0, 1, None, None, 1 - choice, choice)
    writes = [
        (row, donors[bits[k]]) for row, k in enumerate(arms) if bits[k] is not None
    ]
    tokens = [explicit[k - 3] if k in (3, 4) else blank for k in arms]
    return tokens, writes, dest


def prefill(net, tokens, writes, dest):
    layers = net.model.language_model.layers
    if layers[1]._forward_pre_hooks or layers[1]._forward_hooks:
        raise ValueError("Unexpected write hook")
    calls = 0

    def inject(module, args):
        nonlocal calls
        calls += 1
        h = args[0]
        if h.shape[:2] != tokens.shape or dest != tokens.shape[1] - 1:
            raise ValueError("Sliced prefix")
        edited = h.clone()
        for row, donor in writes:
            if not 0 <= donor < dest:
                raise ValueError("Bad donor")
            edited[row, dest] = h[row, donor]
        return (edited, *args[1:])

    with ExitStack() as stack:
        if writes:
            stack.enter_context(layers[1].register_forward_pre_hook(inject))
        cache = net(input_ids=tokens, use_cache=True, logits_to_keep=1).past_key_values
    if calls != int(bool(writes)) or layers[1]._forward_pre_hooks or cache is None:
        raise ValueError("Unexpected injection count")
    return cache


def state_audit(name, net, cache, size, choice):
    usage = inspect(cache, size, name, net.model.language_model.layers)
    items = tensors(cache)
    diffs = []
    for v in items.values():
        if v.shape[0] != 7:
            raise ValueError("Unexpected state batch")
        diffs.append(
            torch.stack(
                [
                    (v[a] - v[b]).abs().max()
                    for a, b in (
                        (1, 2),
                        (0, 1),
                        (0, 2),
                        (5, 2 - choice),
                        (6, 1 + choice),
                    )
                ]
            )
        )
    return {
        "stateDelta": torch.stack(diffs).cpu().numpy(),
        "stateBytes": np.asarray(usage[:, 2:].sum() // 7, dtype=np.int64),
    }


def ask(tail, cache, ids, device):
    # The only path out of prefill is the native cache. Nothing is re-injected.
    start = clock(device)
    branch = deepcopy(cache)
    copied = clock(device)
    out = tail.net(
        input_ids=ids, past_key_values=branch, use_cache=True, logits_to_keep=1
    )
    logits = out.logits[:, -1]
    small = logits.index_select(1, tail.ids).float().cpu().numpy()
    end = clock(device)
    if out.past_key_values.get_seq_length() != cache.get_seq_length() + ids.shape[1]:
        raise ValueError("Cache length mismatch")
    if len(ids) >= 3:
        delta = (logits[1] - logits[2]).abs().max().item()
    elif len(ids) == 2:
        delta = (logits[0] - logits[1]).abs().max().item()
    else:
        delta = 0.0
    return small, delta, [1000 * (copied - start), 1000 * (end - copied)]


@torch.no_grad()
def trial(name, tail, tok, i, choice, pairs, device, arms, prompts=text):
    lines, writes, dest = prefills(tok, i, choice, arms, prompts)
    tokens = torch.tensor(lines, device=device)
    start = clock(device)
    cache = prefill(tail.net, tokens, writes, dest)
    prefill_ms = 1000 * (clock(device) - start)
    if cache.get_seq_length() != len(lines[0]):
        raise ValueError("Unconsumed prefix")
    # Only after prefilling do future offers get encoded.
    questions = [prompts.suffix(tok, i, j, pair) for j, pair in enumerate(pairs)]
    arithmetic, label = prompts.general(tok, i)
    questions.append(arithmetic)
    extra = {}
    if len(arms) == 7:
        extra = state_audit(name, tail.net, cache, len(lines[0]), choice)
    original = tensors(cache)
    versions = {k: t._version for k, t in original.items()}
    responses = []
    for line in questions:
        result = ask(
            tail, cache, torch.tensor([line] * len(arms), device=device), device
        )
        responses.append(result)
    if cache.get_seq_length() != len(lines[0]) or any(
        t._version != versions[k] for k, t in tensors(cache).items()
    ):
        raise ValueError("Original cache was modified")
    scores, delta, cost = zip(*responses, strict=True)
    return {
        "scores": np.stack(scores, axis=1),
        "vocabDelta": np.asarray(delta),
        "lengths": np.asarray([len(lines[0]), *map(len, questions)]),
        "arithmetic": np.asarray(label),
        "timing": np.asarray([prefill_ms, *np.ravel(cost)]),
        **extra,
    }


def direct(pairs, choice):
    start = perf_counter()
    readings = np.take_along_axis(pairs, choice[:, None, None], axis=2)[..., 0].copy()
    return readings, np.array(1e6 * (perf_counter() - start))
