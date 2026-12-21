"""R6862. Blind first-change transfer across disjoint library families."""

import numpy as np
import rtm_repair_dualcheck_data as tools
import rtm_repair_pairwrite_data as text

io, PINS = tools.io, tools.PINS
REG = "b68ad885d486501c701300d751c78045daaf5187"
SEEDS = (686201, 686202)
MODELS = text.MODELS
METHODS = ("top8", "first8", "wide", "zero", "quarter", "half", "threeQuarters", "one")
CASES = ("shared", "independent", "opposite")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-poolrisk-{label}.json"


DEST = file(6862, "data")


def simulate(panel, seed, pairs, n=256):
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n, 6)), axis=1)
    group = idx.repeat(4, axis=1)
    if np.any(group[:, :16, None] == group[:, None, 16:]):
        raise ValueError("Family overlap")
    position = group * 4 + np.arange(24) % 4
    ticket = pairs.reshape(24, 2)[position, rng.integers(2, size=(n, 24))]
    base = tools.LAW[panel, rng.integers(2, size=(n, 24))]
    mask = rng.integers(4, size=(n, 24, 1))
    order = np.arange(4) ^ mask
    perm = np.where(
        rng.integers(2, size=(n, 24, 1)), np.take([0, 2, 1, 3], order), order
    )
    law = np.take_along_axis(base, perm, -1)
    past = rng.random((n, 24, 24))
    hist = (past[..., None] >= law.cumsum(-1)[..., None, :3]).sum(-1).astype(np.uint8)
    start = rng.integers(4, size=(n, 24), dtype=np.uint8)

    def risk():
        return 0.75 * rng.integers(2, size=n) + 0.25 * rng.random(n)

    rho = risk()
    test = np.stack((rho, risk(), 1 - rho), axis=1)
    code = (
        (rng.random((n, 16, 1)) >= law[:, :16].cumsum(-1)[..., :3])
        .sum(-1)
        .astype(np.uint8)
    )
    change = (rng.random((n, 16)) < rho[:, None]) * rng.integers(
        1, 3, size=(n, 16), dtype=np.uint8
    )
    current = start[:, :16] ^ code ^ change
    return {
        "family": group,
        "ticket": ticket[:, 16:],
        "history": hist,
        "start": start,
    }, {"truth": law[:, 16:], "rho": test, "current": current}


def generate():
    pairs = io.load(text.file(6848, "score"), PINS[6848])["pairs"]
    records = [simulate(i, s, pairs) for i, s in enumerate(SEEDS)]

    def stack(k):
        return {key: np.stack([r[k][key] for r in records]) for key in records[0][k]}

    return stack(0), stack(1)


def report():
    public, _ = generate()
    return {
        "run": 6862,
        "registration": REG,
        "seeds": SEEDS,
        "sources": [PINS[k] for k in (6848, 6851)],
        "families": tools.FAMILIES,
        "layout": "Panel by batch by task. First 16 independent support histories from four tools. Last eight are from two disjoint tools. One handover per pair. History adds 24 past transitions. No current outcomes or risks.",
    }, public


if __name__ == "__main__":
    io.save(DEST, *report())
