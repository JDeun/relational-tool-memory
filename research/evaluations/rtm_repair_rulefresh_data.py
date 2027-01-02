"""R7354. New opaque operations with exact and partial prediction matches."""

import numpy as np
import rtm_repair_ruleprobe_data as archive

io, PINS, MODELS, STATES = archive.io, archive.PINS, archive.MODELS, archive.STATES
REG = "69c0819b1de5c69a040f9cbfd50a1efcf8ace5eb"
SEEDS = (735401, 735402, 735403)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-rulefresh-{label}.json"


DEST = file(7354, "data")


def partial_evidence(pairs, polarity, queries, exact):
    """Replace unsupported tickets only. Both controls use the same candidate pairs."""
    from rtm_repair_ruleprobe_programs import pack, predict

    mass = np.repeat(exact[None], 2, axis=0)
    code = (polarity > 0) @ np.array([2, 1])
    groups = np.eye(4, dtype=int)[code]
    scale = np.array([1000000, 1000, 1])
    for j in np.flatnonzero(~exact.any((1, 2))):
        x, y = queries[j]
        values = predict(x)[pairs, None] // scale % 1000
        target = pack(y) // scale % 1000
        for offset in range(2):
            k = (values == np.roll(target, -offset)).sum(-1)
            mass[offset, j] = groups.T @ (2**k - 1)
    return mass


def challenge(old):
    import rtm_repair_rulefresh_tools as tools
    from rtm_repair_ruleprobe_programs import combine

    d = archive.previous.challenge(old, tools=tools, seeds=SEEDS)
    valid, arrays = archive.plan(d["historyExample"], tools.probes())
    observed = archive.observe(arrays["probes"], arrays["chosen"], tools.execute)
    route = d["index"][:, :2].copy()
    detail = archive.infer(valid, arrays, observed, d["example"], route, d["receipt"])
    slots = route @ np.array([2, 1])
    extra = np.empty((2, 128, 4, 2), int)
    for s, (pairs, orientation) in enumerate(valid):
        take = slots == s
        extra[:, take] = partial_evidence(
            pairs, orientation, d["example"][take], detail["mass"][0, take]
        )
    signs = d["receipt"][arrays["reindex"][slots]]
    soft, placebo = np.array(
        [[combine(m, signs * h) for h in STATES[:4]] for m in extra]
    )
    return {**d, **arrays, **detail, "extra": extra, "soft": soft, "placebo": placebo}


def stages(d, field):
    """Assign the five actual rule reads to the original runtime's slot IDs."""
    a = d[field]
    if field == "mass":
        part, rotated = d["extra"]
    elif field == "score":
        part, rotated = d["soft"], d["placebo"]
    else:
        raise ValueError("Unknown field")
    unused = np.zeros_like(a[0])
    return np.stack((part, unused, a[3], a[0], unused, a[6], rotated))


def report():
    old = io.load(archive.DEST, PINS[7339])
    return {
        "run": 7354,
        "registration": REG,
        "sources": [PINS[7339]],
        "seeds": SEEDS,
        "layout": "Fresh 7354 tables with probes 7354039 and balanced name assignment 7354040. Old response permutation and random probe seeds. R7339 format plus extra partial counts, partial and rotated scores. No partial substitution on exact ties.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())
