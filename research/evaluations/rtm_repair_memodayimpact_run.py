"""R8936–37. Run all six restored memory settings independently of query choice."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodayimpact_data as data
import torch
from rtm_repair_memodayanchorread_run import response
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaythin_layer import Binding, Reader, depth


def trials(tail, tok, heads, obs, i, device):
    memory = Binding(tail.net, tok, obs["symbols"][i], [0.5, 0.5])
    neutral = memory.state.detach().clone()
    values = np.empty((2, 6, 4, 7))
    plain = np.empty((2, 4, 2))
    for t, policy in enumerate((i, i + 32)):
        for j in range(4):
            stats, _, _ = response(
                tail, tok, heads, obs, policy, j, 4, device, memory=memory
            )
            plain[t, j] = stats[5:]
        for case in range(6):
            w = float(obs["weights"][case // 2])
            memory.write(t, w if case % 2 else 1 - w)
            for j in range(4):
                stats, _, _ = response(
                    tail, tok, heads, obs, policy, j, 3, device, memory=memory
                )
                values[t, case, j] = stats
        memory.write(t, 0.5)
        if not torch.equal(neutral, memory.state):
            raise ValueError("The inactive address changed or the write persisted")
    return values, plain


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    del ep  # No allocation or reply is given to the read path.
    if device != "cuda":
        raise ValueError("Expected a CUDA run")
    models = []
    for prefix in ("mid", ""):
        fields = {
            k: obs[name + "_" + (prefix + k.title() if prefix else k)]
            for k in ("mean", "scale", "coef")
        }
        models.append(Reader(fields, device))
    rows = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        base = cuda.memory_allocated()
        before = _energy(meter)
        for i in range(32):
            rows.append(trials(tail, tok, models, obs, i, device))
            if i % 4 == 3:
                print("bindings", name, i + 1, flush=True)
        cuda.synchronize()
        after = _energy(meter)
        peak = cuda.max_memory_allocated() - base
    result = (
        np.stack([r for r, _ in rows]).transpose(2, 1, 0, 3, 4).reshape(6, 64, 4, 7)
    )
    plain = np.stack([r for _, r in rows]).swapaxes(0, 1).reshape(64, 4, 2)
    fields = {}
    for k, key in enumerate(("Score", "P", "Gate", "A", "B", "Left", "Right")):
        col = result[..., k]
        fields["intervention" + key] = col.astype(np.int64) if key == "Gate" else col
    return fields | {
        "plain": plain,
        "mJ": np.array([before, after]),
        "peakExtra": np.array(peak),
        "depth": np.array(depth(tail.net)),
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8934,
        capture=collect,
        block=lambda net: depth(net)[1],
        layout="Six direction-by-reliability writes per task. Standalone inactive memory and identical report rows as R8929. Intervention A and B are mid scores, Left and Right are final scores. Device counters cover the full collection.",
    )
