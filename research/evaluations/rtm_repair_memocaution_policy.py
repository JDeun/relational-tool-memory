"""R7698. Keep the last observed result unless an inferred reversal is sufficiently likely."""

import numpy as np
import rtm_repair_memoboundary_policy as bound
import rtm_repair_memodrift_policy as drift

io, PINS, src = drift.io, drift.PINS, drift.src
REG = "5e3fdc9fdcd071dbaa93e074c0322dbb9da2d1a5"
CUTS = np.array([0.75, 0.5, 1.0, 0.625, 0.875])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocaution-{label}.json"


DEST = file(7698, "policy")


def regime(p):
    if not 0 < p < 0.5:
        raise ValueError("Require an exclusive-switch law")
    t = np.arange(64)
    return np.stack(
        [
            np.full(64, p),
            np.full(64, p * p),
            np.zeros(64),
            np.where(t < 32, p, p * p),
            np.where((t < 24) | (t >= 48), p, 0.0),
            np.where(t % 16 < 8, p, p * p),
            np.full(64, (p + p * p) / 2),
        ]
    )


def simulate():
    rng = np.random.Generator(np.random.PCG64(769801))
    cases = []
    for p in (0.1, 0.2, 0.35):
        for c in regime(p):
            q = np.stack([1 - 2 * p + c, p - c, p - c, c], -1)
            np.testing.assert_allclose(q @ drift.BITS, p)
            a = rng.integers(0, 4, size=256, dtype=np.int64)
            u = rng.random((256, 64))
            codes = (u[..., None] >= q.cumsum(1)[None, :, :3]).sum(-1)
            b = np.bitwise_xor.accumulate(codes, axis=1) ^ a[:, None]
            cases.append((p, c, drift.BITS[a], drift.BITS[b]))
    return tuple(map(np.stack, zip(*cases, strict=True)))


def decide(start, seen):
    _, prob, _ = drift.filter_path(start, seen, 1 / 16)
    last = start.copy()
    n, times = seen.shape
    picks = np.empty((n, times, len(CUTS), 2), np.int8)
    chance = np.empty_like(prob)
    for t in range(times):
        i = t % 2
        last[:, i] = seen[:, t]
        chance[:, t] = np.where(last[:, 1 - i], 1 - prob[:, t], prob[:, t])
        picks[:, t] = last[:, None]
        picks[:, t, :, 1 - i] ^= chance[:, t, None] > CUTS + 1e-12
    return picks, chance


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
        "run": 7698,
        "registration": REG,
        "sources": [PINS[7686], PINS[7695]],
        "layout": "Assume marginal change 0.2 for every decision. Each observation indexes the verified past-input response. Simulate 21 schedules, 256 new paths, 64 alternating probes. Change is posterior probability that the hidden item differs from the last observation.",
    }, policy(io.load(bound.DEST, PINS[7695]), io.load(src.DEST, PINS[7686]))


if __name__ == "__main__":
    io.save(DEST, *report())
