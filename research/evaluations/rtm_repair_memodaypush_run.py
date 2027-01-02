"""R8815–16. Contrast at write time and isolated four-request serving costs."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodaypush_data as data
import rtm_repair_memodaypush_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodayserve_run import REPEATS, fork, policy


def contrast(a, b):
    v = 2 * a.float() - b.float()
    norm = v.norm()
    rescaled = v * (a.float().norm() / norm.clamp_min(torch.finfo(torch.float32).tiny))
    return torch.where(norm > 0, rescaled, a).to(a.dtype)


def build(net, ids, dest, donors, writes, boosted):
    layer = net.model.language_model.layers[1]
    if layer._forward_pre_hooks or layer._forward_hooks:
        raise ValueError("Unexpected hook")
    calls = 0

    def inject(module, args):
        nonlocal calls
        calls += 1
        h = args[0]
        if (
            h.shape[:2] != ids.shape
            or dest != ids.shape[1] - 1
            or len(set(donors)) != 2
            or not 0 <= min(donors) < max(donors) < dest
        ):
            raise ValueError("Sliced prefix or invalid donor positions")
        edited = h.clone()
        for row, index in writes:
            other = donors[1 - donors.index(index)]
            a = h[row, index]
            edited[row, dest] = contrast(a, h[row, other]) if row in boosted else a
        return (edited, *args[1:])

    with layer.register_forward_pre_hook(inject):
        cache = net(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    if calls != 1 or layer._forward_pre_hooks or cache.get_seq_length() != ids.shape[1]:
        raise ValueError("Invalid prefix state")
    return cache


def prepare(tail, tok, i, bit, arm, device):
    selected = (0, 1) if arm == 4 else (bit,)
    line, donors, dest = text.prefix(tok, i)
    ids = torch.tensor([line] * len(selected), device=device)
    writes = [(r, donors[b]) for r, b in enumerate(selected)]
    return build(
        tail.net, ids, dest, donors, writes, (0,) if arm == 2 else ()
    ), ids.numel()


def read(tail, cache, lines, device):
    ids = torch.tensor(lines * 9, device=device)
    out = tail.net(
        input_ids=ids,
        past_key_values=fork(cache, len(lines)),
        use_cache=True,
        logits_to_keep=1,
    )
    if out.past_key_values.get_seq_length() != cache.get_seq_length() + ids.shape[1]:
        raise ValueError("Bad suffix consumption")
    return (
        out.logits[:, -1]
        .index_select(1, tail.ids)
        .float()
        .cpu()
        .numpy()
        .reshape(9, len(lines), 8)
    )


def diagnostic(tail, tok, i, bit, pairs, device):
    kinds = (0, 1, 2, 3, 4, 1, 2, 2 - bit, 1 + bit)
    lines, writes, dest = prefills(tok, i, bit, kinds, text)
    ids = torch.tensor(lines, device=device)
    donors = text.prefix(tok, i)[1]
    cache = build(tail.net, ids, dest, donors, writes, range(5, 9))
    audit = {k: t._version for k, t in tensors(cache).items()}
    suffix = [text.suffix(tok, i, j, pair) for j, pair in enumerate(pairs)]
    scores = read(tail, cache, suffix, device)
    math, label = text.general(tok, i)
    check = read(tail, cache, [math], device)
    if cache.get_seq_length() != ids.shape[1] or audit != {
        k: t._version for k, t in tensors(cache).items()
    }:
        raise ValueError("Mutated prefix")
    return {"scores": scores, "mathScores": check[:, 0], "arithmetic": label}


def serve(name, tail, tok, obs, ep, device):
    def measure(k, i):
        return policy(
            tail,
            tok,
            i,
            int(ep["choice"][i]),
            obs["future"][i],
            (0, 1, 2, 4)[k],
            True,
            device,
            prepare_fn=prepare,
            prompts=text,
        )

    for k in range(4):
        measure(k, 0)
    raw = [[None] * 64 for _ in range(4)]
    mj = np.full((4, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for block, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                if k:
                    mj[k, block, 0] = _energy(meter)
                for i in range(block * 8, block * 8 + 8):
                    raw[k][i] = measure(k, i)
                cuda.synchronize()
                if k:
                    mj[k, block, 1] = _energy(meter)
            print("served", name, block, flush=True)
    return {
        "mJ": mj,
        "order": ep["order"],
        "directRepeats": np.array(REPEATS),
        **{
            {"scores": "timedScores", "pred": "timedPred"}.get(key, key): np.asarray(
                [[r[key] for r in group] for group in raw]
            )
            for key in raw[0][0]
        },
    }


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("CUDA required")
    rows = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        cuda.synchronize()
        before = _energy(meter)
        for i in range(64):
            rows.append(
                diagnostic(tail, tok, i, int(ep["choice"][i]), obs["future"][i], device)
            )
            if i % 16 == 15:
                print("diagnostic", name, i + 1, flush=True)
        cuda.synchronize()
        after = _energy(meter)
    return (
        {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        | {"diagnosticMJ": np.array([before, after])}
        | serve(name, tail, tok, obs, ep, device)
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8813,
        capture=collect,
        layout="Nine diagnostic arms, four offers and separate arithmetic. Timed direct, copy, push and copy contrast process four simultaneous requests from tokenization to CPU digits. Peak additional allocations and cache bytes in bytes, device energy brackets eight policies including accounting. CPU indexing reports 512-repeat means without GPU energy.",
    )
