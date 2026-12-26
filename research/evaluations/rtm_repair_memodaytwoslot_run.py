"""R8906–07. Joint write, independent reads and crossed-address negative control."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodaytwoslot_data as data
import rtm_repair_memodaytwoslot_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybulletin_run import arithmetic_index
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaynotice_run import read
from rtm_repair_memodaytransfer_text import general
from torch.nn import functional as F


def plan(tok, i, obs, code):
    args = (
        tok,
        i,
        obs["symbols"][i],
        int(obs["donorOrder"][i]),
        int(obs["taskOrder"][i]),
    )
    blank, donors, positions = text.prefix(*args)
    explicit = [text.prefix(*args, c)[0] for c in range(4)]
    for c, line in enumerate(explicit):
        clean = blank.copy()
        for t, pos in enumerate(positions):
            clean[pos] = blank[donors[(c >> (1 - t)) & 1]]
        if line != clean:
            raise ValueError("Unmatched explicit tokens")
    ids = [blank] * 4 + explicit + [blank] * 12
    # The written value is the prior donor's hidden state. Neither the
    # observed code nor the per-row assignments are inputs to later reads.
    codes = {
        **{j: j % 4 for j in (*range(4), *range(12, 16))},
        17: code,
        18: code ^ 2,
        19: code,
    }
    writes = [
        (row, pos, donors[(c >> (1 - t)) & 1])
        for row, c in codes.items()
        for t, pos in enumerate(positions)
    ]
    return ids, donors, positions, writes


def prefill(net, ids, writes):
    layer = net.model.language_model.layers[1]
    if layer._forward_pre_hooks or layer._forward_hooks:
        raise ValueError("Unexpected hook")
    count = 0

    def write(module, args):
        nonlocal count
        count += 1
        h = args[0]
        if h.shape[:2] != ids.shape:
            raise ValueError("Split prefix")
        out = h.clone()
        for row, dest, src in writes:
            if not (0 <= src < dest < ids.shape[1]):
                raise ValueError("Noncausal memory position")
            out[row, dest] = h[row, src]
        return (out, *args[1:])

    with layer.register_forward_pre_hook(write):
        state = net(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    if count != 1 or layer._forward_pre_hooks or state.get_seq_length() != ids.shape[1]:
        raise ValueError("Unexpected cache construction")
    return state


def memory(cache, donors, positions):
    items = tensors(cache)
    layer = min(k[0] for k in items if k[0] >= 1 and k[1:] == ("values", 0))
    v = items[layer, "values", 0]
    if v.ndim != 4 or v.shape[-2] != cache.get_seq_length():
        raise ValueError("Cache position unavailable")
    vectors = torch.stack(
        [v[:, :, p, :].flatten(1) for p in (*donors, *positions)], dim=1
    )
    return layer, vectors


def resolve(v):
    """Only the explicit external control receives fixed bits without reading V."""
    if v.shape[:2] != (40, 4):
        raise ValueError("Expected 20 states times two answer mappings")
    unit = F.normalize(v.float(), dim=-1, eps=1e-12)
    sim = (unit[:, 2:, None] * unit[:, None, :2]).sum(-1)
    bits = (sim[..., 1] > sim[..., 0]).long()
    rows = bits.reshape(20, 2, 2).clone()
    # Each of these four rows has both slots blank and no write.
    rows[8:12] = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=v.device)[
        :, None, :
    ]
    # Read the other address without changing the stored state.
    rows[12:16] = rows[12:16].flip(-1)
    return sim.reshape(20, 2, 2, 2), rows


def filtered(tail, cache, layout, donors, positions, task, device):
    lines, owner, fill = layout
    field = torch.tensor(owner, device=device)
    captured = []

    def hook(module, args, kwargs):
        _, v = memory(kwargs["past_key_values"], donors, positions)
        cosine, route = resolve(v)
        bit = route[:, :, task].reshape(-1, 1)
        hidden = (field[None] >= 0) & (field[None] != bit)
        captured.append((cosine, route))
        return args, {
            **kwargs,
            "input_ids": kwargs["input_ids"].masked_fill(hidden, fill),
        }

    with tail.net.register_forward_pre_hook(hook, with_kwargs=True):
        scores, _ = read(tail, lines, device, cache, 20)
    if len(captured) != 1:
        raise ValueError("Missing routing intervention")
    return scores, *captured[0]


def trial(tail, tok, i, obs, code, device):
    ids, donors, positions, writes = plan(tok, i, obs, code)
    cache = prefill(tail.net, torch.tensor(ids, device=device), writes)
    audit = {key: t._version for key, t in tensors(cache).items()}
    layer, v = memory(cache, donors, positions)
    cosine = route = None
    scores, math, labels = [], [], []
    for task, p in enumerate((i, i + 32)):
        rows = []
        for pair, display in zip(obs["reports"][p], obs["display"][p], strict=True):
            layout = text.suffix(
                tok, i, task, obs["symbols"][i], obs["questions"][p], pair, int(display)
            )
            arr, s, r = filtered(tail, cache, layout, donors, positions, task, device)
            if not torch.equal(s[:, 0], s[:, 1]) or not torch.equal(r[:, 0], r[:, 1]):
                raise ValueError("Output mapping leaked into routing")
            if cosine is not None and (
                not torch.equal(cosine, s) or not torch.equal(route, r)
            ):
                raise ValueError("Cache changed across queries")
            cosine, route = s, r
            rows.append(arr)
        scores.append(np.stack(rows, axis=1))
        ids_math, answer = general(tok, arithmetic_index(p))
        math.append(read(tail, [ids_math], device, cache, 20, 8)[0][:, 0])
        labels.append(answer)
    if audit != {
        key: t._version for key, t in tensors(cache).items()
    } or cache.get_seq_length() != len(ids[0]):
        raise ValueError("Modified original prefix")
    return {
        "slots": v.float().cpu().numpy(),
        "layer": np.asarray(layer),
        "cosine": cosine[:, 0].cpu().numpy(),
        "actualRoute": route[:, 0].cpu().numpy(),
        "donors": np.asarray(donors),
        "positions": np.asarray(positions),
        "scores": np.stack(scores),
        "mathScores": np.stack(math),
        "arithmetic": np.array(labels),
    }


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("CUDA required")
    rows = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        base = cuda.memory_allocated()
        before = _energy(meter)
        for i in range(32):
            code = int(2 * ep["choice"][i] + ep["choice"][i + 32])
            rows.append(trial(tail, tok, i, obs, code, device))
            if i % 4 == 3:
                print("joint", name, i + 1, flush=True)
        cuda.synchronize()
        after = _energy(meter)
        peak = cuda.max_memory_allocated() - base
    raw = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for k in ("scores", "mathScores", "arithmetic"):
        x = raw[k].swapaxes(0, 1)
        raw[k] = x.reshape(64, *x.shape[2:])
    return raw | {"mJ": np.array([before, after]), "peakExtra": np.array(peak)}


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8904,
        capture=collect,
        layout="32 shared bilingual task pairs, product i with sport i+32 in one language. Scores by 64 policies, 20 states, four requests, two digit mappings, two logits. Code=2*product+sport. V slots in A,B,product,sport order. Energy counter mJ and extra allocation bytes for entire diagnostic only.",
    )
