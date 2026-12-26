"""R8828–29. Commit the selected source to row zero and isolate timing paths."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodayplatform_data as data
import rtm_repair_memodayplatform_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill, prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodayserve_run import REPEATS, fork, policy


def prepare(tail, tok, i, choice, kind, pair, device):
    order = (choice, 1 - choice) if pair else (choice,)
    if kind == "explicit":
        lines = [text.prefix(tok, i, b)[0] for b in order]
        dest = len(lines[0]) - 1
        writes = []
    else:
        line, donors, dest = text.prefix(tok, i)
        lines = [line] * len(order)
        writes = (
            [] if kind == "off" else [(row, donors[b]) for row, b in enumerate(order)]
        )
    ids = torch.tensor(lines, device=device)
    return prefill(tail.net, ids, writes, dest), ids.numel()


def dispatch(tail, tok, i, k, pairs, choice, paired, device):
    if k == 0:
        return policy(tail, tok, i, choice, pairs, 0, True, device)
    pair = bool(paired[min(k, 3) - 1]) if k <= 5 else k == 7
    kind = {4: "explicit", 5: "off"}.get(k, "copy")

    def write(tail, tok, i, read_row, arm, device):
        if read_row != 0 or (arm >= 4) != pair:
            raise ValueError("Output must use fixed slot zero")
        return prepare(tail, tok, i, choice, kind, pair, device)

    # The decoder only sees row 0 or the fixed difference between rows 0 and 1.
    return policy(
        tail,
        tok,
        i,
        0,
        pairs,
        4 if pair else 2,
        True,
        device,
        prepare_fn=write,
        prompts=text,
    )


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
    kinds = (0, 1, 2, 3, 4, 2 - bit, 1 + bit, 1 + bit, 2 - bit)
    lines, writes, dest = prefills(tok, i, bit, kinds, text)
    ids = torch.tensor(lines, device=device)
    cache = prefill(tail.net, ids, writes, dest)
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
        return dispatch(
            tail,
            tok,
            i,
            k,
            obs["future"][i],
            int(ep["choice"][1, i]),
            ep["paired"][1, :, i],
            device,
        )

    for k in range(8):
        measure(k, 0)
    raw = [[None] * 64 for _ in range(8)]
    mj = np.full((8, 8, 2), -1, dtype=np.int64)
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
                diagnostic(
                    tail, tok, i, int(ep["choice"][1, i]), obs["future"][i], device
                )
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
        base=8826,
        capture=collect,
        layout="Nine diagnostic branches in the 25% error condition. Timed arms "
        + ",".join(data.TIMED)
        + ". All model calls decode the first row or fixed row 0 minus row 1. Four co-arriving requests. CPU direct 512-repeat mean. Device mJ brackets eight policies, timing in ms, memory in bytes.",
    )
