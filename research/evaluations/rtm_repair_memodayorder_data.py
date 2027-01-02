"""R8736. Reorder requests while preserving each account's causal history."""

import rtm_repair_memodaybytes_data as prior

REG = "f49dd176ce6ebc03b82f355f57c8284a22cc47c3"
io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
ARMS = (*prior.ARMS, "disabled")
ORDERS = ("global", "immediate", "cohort")
LIMIT = 262144


def file(n, label):
    if n not in range(8736, 8743) or NAMES[n - 8736] != label:
        raise ValueError("Invalid request order trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayorder-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8736]), PINS[n])


def report():
    import rtm_repair_memodaywork_data as work
    from rtm_repair_memodayorder_plan import SEEDS, plan

    return {
        "run": 8736,
        "registration": REG,
        "sources": [PINS[8726], PINS[8733]],
        "arms": ARMS,
        "orders": ORDERS,
        "limit": LIMIT,
        "seeds": SEEDS,
        "layout": "R8726 blocks in three arrival orders. Prompt lengths are for the local accounting audit only.",
    }, {**prior.read(8726), "visits": plan(), "lengths": work.read(8733)["lengths"]}


if __name__ == "__main__":
    io.save(file(8736, "data"), *report())
