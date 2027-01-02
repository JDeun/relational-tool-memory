"""R6868. Audit distinct historical examples from the target or outside tools."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "a914f86950e7408f496bc1647fd1c0e3caba00c2"
SEEDS = (686801, 686802, 686803, 686804, 686805)
FITS = (686806, 686807)
MODELS = ("qwen", "gemma")
CASES = ("shared", "independent", "opposite")
READERS = (
    "internal",
    "tangent",
    "direct",
    "analytical",
    "stable",
    "individual",
    "off",
    "episodeWrite",
    "relationWrite",
    "external",
    "bad",
    "restored",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-riskwrite-{label}.json"


DEST = file(6868, "data")
INPUT = file(6869, "inputs")


def additional(panel, family, risk):
    import rtm_repair_dualcheck_data as tools

    rng = np.random.default_rng(SEEDS[2 + panel])
    shape = family.shape
    base = tools.LAW[panel, rng.integers(2, size=shape)]
    mask = rng.integers(4, size=(*shape, 1))
    order = np.arange(4) ^ mask
    perm = np.where(
        rng.integers(2, size=(*shape, 1)), np.take([0, 2, 1, 3], order), order
    )
    law = np.take_along_axis(base, perm, -1)
    prev = rng.random((*shape, 25))
    transitions = (
        (prev[..., None] >= law.cumsum(-1)[..., None, :3]).sum(-1).astype(np.uint8)
    )
    which = rng.integers(1, 3, size=shape, dtype=np.uint8)
    u = rng.random(shape)
    old = rng.integers(4, size=shape, dtype=np.uint8)
    # Couple scenarios via common underlying draws. Only the threshold changes.
    current = (
        old[:, None]
        ^ transitions[:, None, :, -1]
        ^ ((u[:, None] < risk[..., None]) * which[:, None])
    )
    return transitions[..., :24], old, current


def generate():
    import rtm_repair_poolrisk_data as bank
    import rtm_repair_poolrisk_design as design

    pairs = io.load(bank.text.file(6848, "score"), PINS[6848])["pairs"]
    rows = []
    for j in range(2):
        a, priv = bank.simulate(j, SEEDS[j], pairs, 128)
        family = a["family"][:, 16:].repeat(2, axis=1)
        h, start, current = additional(j, family, priv["rho"])
        if (h[:, :, None, :] == a["history"][:, None, 16:, :]).all(-1).any():
            raise ValueError("Audit record reused for evaluation")
        p, q = design.laws(a["history"])
        local = ((h[..., None] == np.arange(4)).sum(-2) + 0.5) / 26
        alt = (local[..., [1, 0, 3, 2]] + local[..., [2, 3, 0, 1]]) / 2
        d = design.design(p[:, :16], q[:, :16])
        inside = design.design(local, alt)
        a.update(
            localFamily=family,
            localHistory=h,
            localStart=start,
            p=p,
            q=q,
            localP=local,
            localQ=alt,
            select=d["select"][:, 0],
            localSelect=inside["select"][:, 0],
        )
        priv["localCurrent"] = current
        rows.append((a, priv))
    return tuple(
        {k: np.stack([z[i][k] for z in rows]) for k in rows[0][i]} for i in range(2)
    )


def report():
    a, _ = generate()
    return {
        "run": 6868,
        "registration": REG,
        "seeds": SEEDS,
        "sources": [PINS[n] for n in (6848, 6851, 6862, 6863)],
        "cases": CASES,
        "layout": "Two panels and 128 environments. The last eight of 24 tasks are evaluation targets. Two separate groups of 16 potential support tasks use either disjoint or target tools. Each acquisition buys eight pairs before seeing replies. No current settings.",
    }, a


if __name__ == "__main__":
    io.save(DEST, *report())
