"""R7720/21. Apply the relation edit to the decoder and retain episodic controls."""

from time import perf_counter_ns

import numpy as np
import rtm_repair_memopolar_layer as base
import torch
from rtm_repair_memopolar_layer import project, shifts

old, restore, MODES, Joint = base.old, base.restore, base.MODES, base.Joint


def gate(signals):
    if signals.ndim != 3 or signals.shape[1:] != (2, 6):
        raise ValueError("Two tools and six evidence channels required")
    return (
        signals[..., 3:].sum(-1, keepdim=True).abs()
        < 0.5 * signals[..., :3].sum(-1, keepdim=True).abs()
    )


def paths(tail, rec, nets, x, orientation):
    if len(nets) != 3:
        raise ValueError("Three fixed checkpoints required")
    a, b, signals = nets[0](rec["h"], x, orientation)
    c, d, _ = nets[1](rec["h"], x, orientation)
    u, v, _ = nets[2](rec["h"], x, orientation)
    steps = shifts(b)
    internal = project(tail, rec, "internal", steps)
    external = project(tail, rec, "external", shifts(d))
    selective = b + a * gate(signals)
    parts = [
        project(tail, rec, "internal", shifts(y)[:4]) for y in (a, a + b, selective)
    ]
    linear = old.render(tail, rec, "bilinear", *(u + v).unbind(1))
    both = project(tail, rec, "external", shifts(c + d)[:4])
    return (
        torch.cat([internal, external, *parts, linear[None], both]),
        torch.stack(steps),
        signals,
        base.prior.prior.side_logits(signals),
    )


def measure(tail, rec, nets, x, orientation):
    # All inputs already on the device. Rotate order after warm-up.
    def one(k):
        mode = MODES[k // 2]
        _, b, _ = nets[k // 2](rec["h"], x, orientation)
        shifts6 = shifts(b)
        if k % 2 == 0:
            y = project(tail, rec, mode, shifts6[:4])
            return (y[0] - y[1] - y[2] + y[3]) / 4
        y = project(
            tail,
            rec,
            mode,
            [shifts6[i] for i in (0, 4, 5)] + [torch.zeros_like(b[:, 0])],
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
