"""R8763. Matched reservation inputs for timing the response stage."""

import rtm_repair_memodaybranch_data as prior

io, PINS, NAMES, MODELS = prior.io, prior.PINS, prior.NAMES, prior.MODELS
ARMS = (
    "direct",
    "off",
    "internalSingle",
    "explicitSingle",
    "internalPair",
    "explicitPair",
)
REG = "85f7378b3c126173ef5c62ccdc1da50ff37474f6"
SEED = 876301
TIES = 876302


def file(n, label):
    if n not in range(8763, 8770) or NAMES[n - 8763] != label:
        raise ValueError("Invalid serving trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayserve-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8763]), PINS[n])


def report():
    from rtm_repair_memodaytransfer_service import inputs

    obs = inputs(SEED, TIES)
    return {
        "run": 8763,
        "registration": REG,
        "sources": [],
        "seeds": [SEED, TIES],
        "layout": "Same locker task on fresh policies. Keep only the changed-or-conflict arm and its 24 probes.",
    }, {k: v[0] if k in ("calls", "probe", "choice") else v for k, v in obs.items()}


if __name__ == "__main__":
    io.save(file(8763, "data"), *report())
