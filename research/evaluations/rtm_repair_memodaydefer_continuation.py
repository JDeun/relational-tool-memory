"""R8721–22. Keep the generated day token entirely outside the second input."""

import numpy as np
import torch
from rtm_prefix_cache import inspect, tensors
from rtm_repair_memodaystatus_data import cue
from rtm_repair_memomatrix_layer import rms


def inputs(tok, line):
    text = cue(str(line))
    suffix = (
        "\n같은 주문입니다. 배송일 번호를 다시 답하세요. 번호:"
        if any("가" <= v <= "힣" for v in line)
        else "\nSame order. Repeat its delivery day number. Number:"
    )
    return list(tok(text, add_special_tokens=True).input_ids), list(
        tok(suffix, add_special_tokens=False).input_ids
    )


def step(tail, tokens, edits, past=None):
    # None of the token IDs depend on the preceding edit or output.
    calls = 0

    def write(module, args):
        nonlocal calls
        calls += 1
        h = args[0]
        if h.shape[0] != len(edits) or h.shape[-1] != edits.shape[-1]:
            raise AssertionError("Unequal branch geometry")
        y = h.clone()
        y[:, -1] += rms(h[:, -1]) * edits
        return (y, *args[1:])

    tail._guard()
    with tail.block.mlp.register_forward_pre_hook(write):
        out = tail.net(
            input_ids=tokens, use_cache=True, past_key_values=past, logits_to_keep=1
        )
    if calls != 1 or out.past_key_values is None:
        raise AssertionError("Missing write or continuation state")
    return out.logits[:, -1], out.past_key_values


def differences(store):
    states = tensors(store)
    if not states or any(t.shape[0] != 5 for t in states.values()):
        raise ValueError("Missing branch dimension")
    return torch.stack(
        [(t[1:] - t[:1]).abs().reshape(4, -1).amax(-1) for t in states.values()]
    )


@torch.no_grad()
def probe(tail, tok, name, public, ep, device):
    writer = torch.as_tensor(ep[name + "_writer"], device=device)
    zero = torch.zeros_like(writer[0])
    day = ep["dates"][public["orders"][0, public["probe"]] // 4]
    records = []
    for idx, pair in zip(public["probe"], day, strict=True):
        prefix, suffix = inputs(tok, public["test"][idx])
        left, right = writer[pair.tolist()].unbind()
        # Five branches: disabled, A, B, A re-applied, B re-applied.
        initial = torch.stack([zero, left, right, left, right])
        repeated = torch.stack([zero, zero, zero, left, right])
        x = torch.tensor([prefix] * 5, device=device)
        y = torch.tensor([suffix] * 5, device=device)
        first, cache = step(tail, x, initial)
        usage = inspect(cache, len(prefix), name, tail.net.model.language_model.layers)
        before = differences(cache)
        later, continued = step(tail, y, repeated, cache)
        after = differences(continued)
        if continued.get_seq_length() != len(prefix) + len(suffix):
            raise AssertionError("Unconsumed follow-up")
        records.append(
            {
                "probeFirst": first.index_select(1, tail.ids).cpu().numpy(),
                "probeNext": later.index_select(1, tail.ids).cpu().numpy(),
                "probeDiff": (later[1:] - later[:1]).abs().amax(-1).cpu().numpy(),
                "probeBefore": before.cpu().numpy(),
                "probeAfter": after.cpu().numpy(),
                "probeFullTop": later.argmax(-1).cpu().numpy(),
                "probeLengths": np.array([len(prefix), len(suffix), later.shape[-1]]),
                "probeBytes": np.asarray(usage[:, 2:].sum() // 5, dtype=np.int64),
            }
        )
        del first, later, cache, continued
    return {k: np.stack([r[k] for r in records]) for k in records[0]}
