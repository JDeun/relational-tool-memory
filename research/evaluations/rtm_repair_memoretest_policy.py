"""R7701. Retest a fixed 5/8 threshold under seven change frequencies."""

import numpy as np
import rtm_repair_memoboundary_policy as bound
import rtm_repair_memodrift_policy as drift
from rtm_repair_memocaution_policy import CUTS, decide, regime

io, PINS, src = drift.io, drift.PINS, drift.src
REG = "ee9cd0111b662077ed92fc6ae880e548a2a809e8"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoretest-{label}.json"


DEST = file(7701, "policy")


def simulate():
    rng = np.random.Generator(np.random.PCG64(770101))
    cases = []
    for p in (0.1, 0.2, 0.35, 0.05, 0.15, 0.30, 0.40):
        for c in regime(p):
            q = np.stack([1 - 2 * p + c, p - c, p - c, c], -1)
            np.testing.assert_allclose(q @ drift.BITS, p)
            a = rng.integers(0, 4, size=512, dtype=np.int64)
            u = rng.random((512, 64))
            codes = (u[..., None] >= q.cumsum(1)[None, :, :3]).sum(-1)
            b = np.bitwise_xor.accumulate(codes, axis=1) ^ a[:, None]
            cases.append((p, c, drift.BITS[a], drift.BITS[b]))
    return tuple(map(np.stack, zip(*cases, strict=True)))


def policy(old, d):
    np.testing.assert_array_equal(old["responses"], d["runs"][:, :, 0])
    if np.any(old["responses"][..., 1] == old["responses"][..., 2]):
        raise ValueError("Ambiguous intervention")
    rates, joint, start, truth = simulate()
    seen = np.stack([truth[:, :, t, t % 2] for t in range(64)], axis=2)
    pick, change = map(
        np.stack,
        zip(*(decide(a, b) for a, b in zip(start, seen, strict=True)), strict=True),
    )
    return {
        "start": start,
        "seen": seen,
        "truth": truth,
        "pick": pick,
        "change": change,
        "rate": rates,
        "joint": joint,
        "cuts": CUTS,
    }


def report():
    return {
        "run": 7701,
        "registration": REG,
        "sources": [PINS[7686], PINS[7695]],
        "layout": "Assume marginal change 0.2 for every decision. Each observation indexes the verified past-input response. Simulate 49 schedules, 512 new paths, 64 alternating probes. Change is posterior probability that the hidden item differs from the last observation.",
    }, policy(io.load(bound.DEST, PINS[7695]), io.load(src.DEST, PINS[7686]))


if __name__ == "__main__":
    io.save(DEST, *report())
