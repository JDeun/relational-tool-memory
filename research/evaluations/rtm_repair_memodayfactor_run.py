"""R8805–06. Same source interventions under a crossed wording and symbol design."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodayfactor_data as data
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill, prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodayfactor_text import Prompts
from rtm_repair_memodayonestate_run import collect_rows
from rtm_repair_memodaypair_run import clock


def measure(tail, tok, i, bit, pairs, device, prompts):
    arms = 7
    lines, writes, dest = prefills(tok, i, bit, tuple(range(arms)), prompts)
    ids = torch.tensor(lines, device=device)
    cache = prefill(tail.net, ids, writes, dest)
    audit = {k: t._version for k, t in tensors(cache).items()}
    suffix = [prompts.suffix(tok, i, j, pair) for j, pair in enumerate(pairs)]
    h, s, error, n = collect_rows(tail, cache, suffix, arms, device, i % 8 == 0)
    math, label = prompts.general(tok, i)
    _, arith, err, count = collect_rows(tail, cache, [math], arms, device)
    if cache.get_seq_length() != ids.shape[1] or audit != {
        k: t._version for k, t in tensors(cache).items()
    }:
        raise ValueError("Mutated prefix")
    return {
        "hidden": h,
        "scores": s,
        "mathScores": arith[:, 0],
        "arithmetic": label,
        "projectionMax": max(error, err),
        "tokens": ids.numel() + n + count,
        "cacheBytes": sum(
            t.numel() * t.element_size() for t in tensors(cache).values()
        ),
    }


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        rows = []
        for cell in range(4):
            prompts = Prompts(*divmod(cell, 2))
            cases = []
            cuda.reset_peak_memory_stats()
            start = clock(device)
            before = _energy(meter)
            for i in range(64):
                cases.append(
                    measure(
                        tail,
                        tok,
                        i,
                        int(ep["choice"][i]),
                        obs["future"][i],
                        device,
                        prompts,
                    )
                )
                if i % 16 == 15:
                    print(name, cell, i + 1, flush=True)
            rows.append(
                {
                    "durationS": clock(device) - start,
                    "mJ": np.array([before, _energy(meter)]),
                    "peak": cuda.max_memory_allocated(),
                    **{k: np.stack([r[k] for r in cases]) for k in cases[0]},
                }
            )
    raw = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for k in ("cacheBytes", "tokens", "arithmetic"):
        np.testing.assert_array_equal(raw[k][::2], raw[k][1::2])
    return raw


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8803,
        capture=collect,
        layout="Wording x symbols 00,01,10,11. Each cell 64 policies x 7 branches x 4 orders, with a separate native arithmetic question. Energy and wall time include diagnostic replays, tokens exclude them.",
    )
