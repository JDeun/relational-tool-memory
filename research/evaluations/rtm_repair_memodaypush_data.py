"""R8813. Matched reservation inputs for timing the response stage."""

import rtm_repair_memodaybranch_data as prior

io, PINS, NAMES, MODELS = prior.io, prior.PINS, prior.NAMES, prior.MODELS
ARMS = (
    "off",
    "copyA",
    "copyB",
    "explicitA",
    "explicitB",
    "pushA",
    "pushB",
    "damaged",
    "restored",
)
REG = "e837ff68e0aac8c6b2956abc8b47d11e193830e3"
SEED = 881301
TIES = 881302


def file(n, label):
    if n not in range(8813, 8820) or NAMES[n - 8813] != label:
        raise ValueError("Invalid serving trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypush-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8813]), PINS[n])


def labels():
    from rtm_repair_memodaytransfer_service import labels as answer

    return answer(SEED)


def report():
    from rtm_repair_memodaytransfer_service import inputs

    obs = inputs(SEED, TIES)
    return {
        "run": 8813,
        "registration": REG,
        "sources": [],
        "seeds": [SEED, TIES],
        "layout": "Meeting-room tool assignments on fresh policies. Keep only the changed-or-conflict arm and its 24 probes.",
    }, {k: v[0] if k in ("calls", "probe", "choice") else v for k, v in obs.items()}


if __name__ == "__main__":
    io.save(file(8813, "data"), *report())
