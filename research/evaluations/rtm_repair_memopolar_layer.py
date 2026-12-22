"""Four symmetric writes from a single pair of frozen memory edits."""

from time import perf_counter_ns

import numpy as np
import rtm_repair_memofactor_layer as prior
import torch

old, restore, MODES, Joint = prior.old, prior.restore, prior.MODES, prior.Joint


def shifts(pair):
    left, right = pair.unbind(1)
    return (left + right, left - right, right - left, -(left + right), left, right)


def project(tail, rec, mode, deltas):
    zero = torch.zeros_like(deltas[0])
    return torch.stack([old.render(tail, rec, mode, d, zero) for d in deltas])


def paths(tail, rec, nets, x, orientation):
    if len(nets) != 3:
        raise ValueError("Three fixed checkpoints required")
    a, b, signals = nets[0](rec["h"], x, orientation)
    c, d, _ = nets[1](rec["h"], x, orientation)
    u, v, _ = nets[2](rec["h"], x, orientation)
    steps = shifts(a + b)
    internal = project(tail, rec, "internal", steps)
    external = project(tail, rec, "external", shifts(c + d))
    parts = [project(tail, rec, "internal", shifts(y)[:4]) for y in (a, b, (a + b) / 2)]
    linear = old.render(tail, rec, "bilinear", *(u + v).unbind(1))
    return (
        torch.cat([internal, external, *parts, linear[None]]),
        torch.stack(steps),
        signals,
        prior.prior.side_logits(signals),
    )


def measure(tail, rec, nets, x, orientation):
    # All inputs already on the device. Rotate order after warm-up.
    def one(k):
        mode = MODES[k // 2]
        a, b, _ = nets[k // 2](rec["h"], x, orientation)
        shifts6 = shifts(a + b)
        if k % 2 == 0:
            y = project(tail, rec, mode, shifts6[:4])
            return (y[0] - y[1] - y[2] + y[3]) / 4
        y = project(
            tail,
            rec,
            mode,
            [shifts6[i] for i in (0, 4, 5)] + [torch.zeros_like(a[:, 0])],
        )
        return y[0] - y[1] - y[2] + y[3]

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    vals = np.empty((20, 4))
    for step in range(24):
        for j in range(4):
            k = (step + j) % 4
            sync()
            start = perf_counter_ns()
            value = one(k)
            sync()
            ns = perf_counter_ns() - start
            if step >= 4:
                vals[step - 4, k] = ns / 1.0e6
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite timed readout")
    return vals
