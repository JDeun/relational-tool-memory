"""R8929–30. Preserve one report and intervene only on credible disagreement."""

import sys
from functools import partial
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodayanchorread_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaythin_run import collect as measure


def calibrate(tail, tok, obs, device):
    # Both regressions use exactly the same old inputs from one backbone pass.
    rows = []
    old = layer.calibrate(
        tail, tok, obs, device, observer=lambda h: rows.append(h.cpu().numpy())
    )
    mid = np.concatenate(rows).reshape(old["trainHidden"].shape)
    fitted = layer.fit(mid, obs["trainTruth"])
    info = {
        "midHidden": mid,
        "midMean": fitted["mean"],
        "midScale": fitted["scale"],
        "midCoef": fitted["coef"],
    }
    return old | info, (layer.Reader(fitted, device), layer.Reader(old, device))


def residual(pair, p, probe, enabled):
    """Return the original two rows unless the other source outweighs the anchor."""
    prefers_b = p > 0.5
    a, b = probe.unbind()
    conflict = (a > 0) != (b > 0)
    strength_a = (1 - p) * a.tanh().abs()
    strength_b = p * b.tanh().abs()
    exceeds = torch.where(prefers_b, strength_a > strength_b, strength_b > strength_a)
    trigger = (
        (conflict & exceeds & ((p - 0.5).abs() > 1e-5))
        if enabled
        else torch.zeros_like(conflict)
    )
    edit = pair * 0.25 + pair.flip(0) * 0.75
    selected = torch.stack((~prefers_b, prefers_b))
    return torch.where((selected & trigger)[:, None], edit, pair), trigger


def response(tail, tok, heads, obs, i, j, k, device, *, memory=None, external=None):
    if k in (0, 3, 4, 5):
        if memory is None or external is not None:
            raise ValueError("Internal read cannot receive the source")
    elif k not in (1, 2, 6) or memory is not None or external is None:
        raise ValueError("Invalid external control")
    q = obs["questions"][i]
    pair = obs["reports"][i, j]
    fields = [pair[int(external)]] if k == 1 else pair
    lines = [layer.prompt(tok, i, q, r) for r in fields]
    args = {}
    if memory is not None:
        args.update(binding=memory, task=i // 32)
    if k == 6:
        args["probability"] = external
    trace = []

    def change(rows, p):
        probe = heads[0](rows, i % 2)
        out, gate = residual(rows, p, probe, k in (3, 6))
        trace.append((probe, gate))
        return out

    if k >= 3:
        args["transform"] = change
    h, p, n = layer.early(tail.net, lines, device, **args)
    scores = heads[1](h, i % 2)
    if p is None:
        p = h.new_tensor(external)
    if k == 2:
        verdict = (1 - p) * scores[0] + p * scores[1]
    elif k >= 3:
        verdict = torch.where(
            (p - 0.5).abs() <= 1e-5,
            scores.mean(),
            torch.where(p > 0.5, scores[1], scores[0]),
        )
    else:
        verdict = scores.mean()
    if len(trace) != int(k >= 3):
        raise ValueError("Unexpected intervention count")
    probe, gate = trace[0] if trace else (h.new_zeros(2), h.new_zeros(()))
    stats = (
        torch.stack(
            (verdict, p, gate.float(), probe[0], probe[1], scores[0], scores[-1])
        )
        .cpu()
        .tolist()
    )
    return stats, n, h


def serve(tail, tok, heads, obs, ep, _threshold, i, k, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    memory = None
    results = []
    for policy in (i, i + 32):
        for j in range(4):
            torch.cuda.reset_peak_memory_stats()
            start = now()
            if k in (0, 3, 4, 5):
                if memory is None:
                    memory = layer.remember(tail, tok, obs, ep, i, 5 if k == 5 else 3)
                external = None
            else:
                external = layer.experience(ep, policy, k)
            stats, n, h = response(
                tail,
                tok,
                heads,
                obs,
                policy,
                j,
                k,
                device,
                memory=memory,
                external=external,
            )
            answer = int(stats[0] > 0)
            del h
            torch.cuda.synchronize()
            ms = (now() - start) / 1e6
            y, p, gate, a, b, left, right = stats
            results.append(
                {
                    "timedPred": answer,
                    "timedScore": y,
                    "timedP": p,
                    "timedGate": int(gate),
                    "timedA": a,
                    "timedB": b,
                    "left": left,
                    "right": right,
                    "tokens": n,
                    "wallMs": ms,
                    "peakExtra": torch.cuda.max_memory_allocated() - base,
                    "stateBytes": 0
                    if memory is None
                    else memory.state.untyped_storage().nbytes(),
                }
            )
    return {k: np.array([r[k] for r in results]).reshape(2, 4) for k in results[0]}


def diagnostics(tail, tok, heads, obs, ep, i, device):
    memory = layer.remember(tail, tok, obs, ep, i, 3)
    binding = memory.state.cpu().numpy().copy()
    capture = np.empty((4, 2, 4, 7))
    hidden = []
    for step, flip in enumerate((None, i, i + 32, None)):
        for task, policy in enumerate((i, i + 32)):
            if step:
                memory.write(task, layer.experience(ep, policy, 3, flip))
        for task, policy in enumerate((i, i + 32)):
            arm = (0, 1 + task, 2 - task, 3)[step]
            for j in range(4):
                stats, _, h = response(
                    tail, tok, heads, obs, policy, j, 3, device, memory=memory
                )
                capture[arm, task, j] = stats
                if step == 0:
                    hidden.append(h.cpu().numpy())
    np.testing.assert_array_equal(memory.state.cpu().numpy(), binding)
    result = {
        "binding": binding,
        "diagnosticHidden": np.stack(hidden).reshape(2, 4, 2, -1),
    }
    for col, name in enumerate(("Score", "P", "Gate", "A", "B", "Left", "Right")):
        values = capture[..., col]
        result["intervention" + name] = (
            values.astype(np.int64) if name == "Gate" else values
        )
    return result


collect = partial(measure, trainer=calibrate, timer=serve, intervene=diagnostics)

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8927,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="Same paired schedules and cost units as R8915. Seven methods in arms order. A,B are probe scores for arms 3-6 only, left and right are final readouts (single duplicated on arm 1). Interventions observed, own reversal, other reversal, restoration. Two readers fitted jointly before timing.",
    )
