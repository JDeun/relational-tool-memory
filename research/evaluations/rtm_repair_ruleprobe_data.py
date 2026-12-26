"""R7339. Probe selection is complete before any live request is passed to inference."""

import numpy as np
import rtm_repair_latepair_data as previous

io, PINS, MODELS, STATES = previous.io, previous.PINS, previous.MODELS, previous.STATES
REG = "dd30215cba7460f49bc8efbb92d32f22b508b04d"
SEEDS = (733901, 733902, 733903)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ruleprobe-{label}.json"


DEST = file(7339, "data")


def plan(history, probes):
    from rtm_repair_ruleprobe_programs import conflicts, discover

    order = np.random.default_rng(733905).integers(2, size=(16, 2))
    reindex = 4 * np.arange(16)[:, None] + np.arange(2) + 2 * order
    shuffled = history[np.stack([reindex, reindex ^ 2], axis=-1)]
    plausible = [discover(row) for row in shuffled]
    collision = np.stack(
        [conflicts(v, x) for (v, _), x in zip(plausible, probes, strict=True)]
    )
    random = np.random.default_rng(733904).integers(4, size=16)
    chosen = np.stack((np.zeros_like(random), random, collision.argmin(1)), -1)
    return plausible, {
        "reindex": reindex,
        "collision": collision,
        "counts": np.array([len(x) for x, _ in plausible]),
        "chosen": chosen,
        "probes": probes,
    }


def observe(probes, chosen, execute):
    return np.array(
        [
            [
                [execute(s // 2, side, probes[s, col]) for side in range(2)]
                for col in row
            ]
            for s, row in enumerate(chosen)
        ]
    )


def infer(plausible, arrays, observed, requests, route, receipt):
    from rtm_repair_ruleprobe_programs import combine, evidence

    slots = route @ np.array([2, 1])
    mass = np.zeros((7, 128, 4, 2), dtype=int)
    survivors = np.zeros((7, 16), dtype=int)
    for slot, (p, polarity) in enumerate(plausible):
        keep = slots == slot
        for method in range(7):
            probe, ans = None, None
            if method:
                j = (method - 1) % 3
                probe = arrays["probes"][slot, arrays["chosen"][slot, j]]
                ans = observed[slot, j, :: (1 if method <= 3 else -1)]
            mass[method, keep], survivors[method, slot] = evidence(
                p, polarity, probe, ans, requests[keep]
            )
    signs = receipt[arrays["reindex"][slots]]
    score = np.stack([[combine(m, signs * h) for h in STATES[:4]] for m in mass])
    return {"mass": mass, "score": score, "survivors": survivors, "observed": observed}


def challenge(old):
    import rtm_repair_ruleprobe_tools as tools

    data = previous.challenge(old, tools=tools, seeds=SEEDS)
    valid, arrays = plan(data["historyExample"], tools.probes())
    observed = observe(arrays["probes"], arrays["chosen"], tools.execute)
    detail = infer(
        valid,
        arrays,
        observed,
        data["example"],
        data["index"][:, :2].copy(),
        data["receipt"],
    )
    return {**data, **arrays, **detail}


def report():
    import rtm_repair_originprobe_data as parent

    old = io.load(parent.DEST, PINS[7324])
    return {
        "run": 7339,
        "registration": REG,
        "sources": [PINS[7324]],
        "seeds": SEEDS,
        "layout": "Tables 7339, independent candidate inputs 7339039. Prior responses shuffled with 733905. Chosen = fixed first, seeded 733904 random, minimum unordered collisions. Probe bank of counts and scores indexes none, fixed, random, active, then same three with swapped probe. Counts by two receipt directions and current output side.",
    }, challenge(old)


if __name__ == "__main__":
    io.save(DEST, *report())
