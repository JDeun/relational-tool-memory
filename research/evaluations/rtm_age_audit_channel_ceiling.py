"""R1549. Outward-rounded trust-odds ceilings against every registered channel control."""

from fractions import Fraction

import numpy as np
import rtm_age_audit_trust as experiment
import torch

score = experiment.score
UNIT = 2**48
LIMITS = ((1, 1), (5, 4), (2, 1), (4, 1), (8, 1), (1, 0))


def oracle(y, a, q, k):
    # Exact for the binary floating-point inputs, rounded down only at the end.
    assert y in (0, 1)
    u, v = (abs(Fraction(float(p)) - int(y)) for p in a)
    weight = Fraction(float(q))
    assert 0 < weight < 1 and max(u, v) <= 1
    hi, lo = k
    assert hi >= lo >= 0 and hi > 0
    if u > v:
        hi, lo = lo, hi
    left, right = hi * weight, lo * (1 - weight)
    cost = ((left * u + right * v) / (left + right)) ** 2
    return (cost.numerator * UNIT) // cost.denominator


def ceiling(a, q, y, k):
    assert a.shape == q.shape == (*y.shape, 2)
    out = np.empty_like(a, dtype=np.int64)
    for i, j in np.ndindex(y.shape):
        for flag in (0, 1):
            out[i, j, flag] = oracle(
                y[i, j], a[i, j] if flag == 0 else a[i, j, ::-1], q[i, j, flag], k
            )
    return out


def upward(p, y):
    values = []
    for x, t in zip(p.flat, np.broadcast_to(y[..., None], p.shape).flat, strict=True):
        u, d = float(x).as_integer_ratio()
        values.append(((u - int(t) * d) ** 2 * UNIT + d * d - 1) // (d * d))
    return np.array(values, dtype=np.int64).reshape(p.shape)


def report(delta):
    assert delta.shape == (64, 64, 2) and delta.dtype == np.int64
    assert abs(delta).max() <= UNIT
    # Sums over sites fit signed 64 bits. Scale the uniform case in Python integers.
    rows = delta.reshape(4, 16, 64, 2).sum(2)
    normal = int(rows[..., 0].sum())
    flipped = int(rows[..., 1].sum())
    worst = normal + int(np.minimum((rows[..., 1] - rows[..., 0]).min(1), 0).sum())
    denominator = 4096 * UNIT
    random = normal * 15 + flipped
    assert worst <= normal and worst * 16 <= random
    return {
        "cleanNumerator": str(normal),
        "uniformNumerator": str(random),
        "worstNumerator": str(worst),
        "clean": normal / denominator,
        "uniform": random / (16 * denominator),
        "worst": worst / denominator,
        "excluded": normal * 2000 < denominator
        or random * 2000 < 16 * denominator
        or worst < 0,
    }


def run():
    data, forecasts, bits, y, _, _ = score.load(experiment.SOURCE)
    block = data["held"]
    a = score.orient(np.array(block["answers"]), bits)
    q = score.orient(experiment.channel.reliability(np.array(block["pi"])), bits)
    controls = {name: upward(p, y) for name, p in forecasts.items()}
    upper = {}
    previous = None
    for hi, lo in LIMITS:
        cost = ceiling(a, q, y, (hi, lo))
        if previous is not None:
            assert (cost <= previous).all()
        previous = cost
        panels = {}
        for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
            panels[name] = {k: report((v - cost)[sl]) for k, v in controls.items()}
        upper[f"{hi}/{lo}" if lo else "unrestricted"] = panels
    return {
        "run": 1549,
        "newTargets": 0,
        "source": experiment.SOURCE,
        "denominator": str(4096 * UNIT),
        "uniformDenominator": str(16 * 4096 * UNIT),
        "bounds": upper,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    experiment.seal.b.decoder.print_report(run())
