"""R8889–90. Measure incremental neutral report references on GB10."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import numpy as np
import rtm_repair_memodayblankreport_data as data
import rtm_repair_memodaynotice_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaynotice_run import prepare, read


def reference(tail, tok, i, k, question, device):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    begin = now()
    cpu0 = cpu()
    if k == 0:
        cache = None
        x, n = read(tail, text.direct(tok, i, question, "—"), device)
        scores = np.repeat(x, 2, axis=0)
    else:
        kind, bit = (
            ("off", 0),
            ("copy", 0),
            ("copy", 1),
            ("explicit", 0),
            ("explicit", 1),
        )[k - 1]
        cache, n = prepare(tail, tok, i, bit, kind, False, device)
        rows = []
        for display in (0, 1):
            lines = text.suffix(tok, i, question, ("—", "—"), display)
            y, used = read(tail, lines, device, cache)
            rows.append(y[0])
            n += used
        scores = np.stack(rows)
    torch.cuda.synchronize()
    elapsed = (now() - begin) / 1e6
    cost = (cpu() - cpu0) / 1e6
    size = (
        0
        if cache is None
        else sum(v.numel() * v.element_size() for v in tensors(cache).values())
    )
    return {
        "scores": scores,
        "wallMs": elapsed,
        "cpuMs": cost,
        "peakExtra": torch.cuda.max_memory_allocated() - base,
        "cacheBytes": size,
        "baseBytes": base,
        "tokens": n,
        "forwards": 1 if k == 0 else 3,
    }


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda" or set(obs) != {"questions", "display"}:
        raise ValueError("Expected only questions and layout")

    def measure(k, i):
        return reference(tail, tok, i, k, obs["questions"][i], device)

    for k in range(6):
        measure(k, 0)
    raw = [[None] * 64 for _ in range(6)]
    mj = np.full((6, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for block, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                mj[k, block, 0] = _energy(meter)
                for i in range(block * 8, block * 8 + 8):
                    raw[k][i] = measure(k, i)
                cuda.synchronize()
                mj[k, block, 1] = _energy(meter)
            print("reference", name, block, flush=True)
    return {
        "mJ": mj,
        "order": ep["order"],
        **{
            key: np.asarray([[row[key] for row in arm] for arm in raw])
            for key in raw[0][0]
        },
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8887,
        capture=collect,
        layout="Six neutral arms by 64 policies. Scores by A/B display order, mapping, digit. The direct pair is computed once then repeated. Other arms prefill once and process both orders. Reference computation alone in ms, allocation in bytes, device mJ per eight.",
    )
