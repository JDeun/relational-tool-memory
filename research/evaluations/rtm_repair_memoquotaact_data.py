"""R8041. Native receipts, a preregistered population shift and a public decoder view."""

import numpy as np
import rtm_prefix_locks as locks
import rtm_regex_alert as io

PINS = locks.PINS
REG = "adc5d8b3a793d0c4beabc74b51be5604956fc789"
MODELS = ("qwen", "gemma")
ARMS = (
    "slot",
    "off",
    "text",
    "noJoint",
    "noIndividuals",
    "noPast",
    "noProbe",
    "flipPast",
    "restore",
    "external",
)
SEED = 804101


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotaact-{label}.json"


DEST = file(8041, "data")


def population(d):
    m = d["mode"]
    repeat = np.where(d["site"] == "north", 0.75, 0.875)
    consistent = ((m == 3) == d["past"]) == (d["reliability"] == 0)
    weight = np.where(m < 2, 0.25, 0.5 * np.where(consistent, repeat, 1 - repeat)) / 16
    for site in ("north", "south"):
        np.testing.assert_allclose(weight[d["site"] == site].sum(), 1, atol=1e-12)
    return weight


def schedule():
    rng = np.random.default_rng(SEED)
    steps = []
    tasks = []
    for _ in range(4):
        lane, quantity = (rng.permutation(64).reshape(8, 8) for _ in range(2))
        for i in range(8):
            steps.extend((lane[i], quantity[i]))
            tasks.extend((0, 1))
    return np.array(steps), np.array(tasks)


def public(d):
    bits = np.column_stack(
        [d[k] for k in ("past", "current", "probe", "reliability")]
        + [d["preferred"] == "slate"]
    )
    if not np.isin(bits, [0, 1]).all():
        raise ValueError("Invalid observation")
    if not (d["site"][:64] == "north").all() or not (d["site"][64:] == "south").all():
        raise ValueError("Unexpected train or test rows")
    result = {
        k: d[k].copy()
        for k in ("site", "transport", "preferred", "general", "steps", "task")
    }
    return {
        **result,
        "keys": bits.astype(np.float32) * 2 - 1,
        "train": d["target"][:64].copy(),
        "mass": d["weight"][:64].copy(),
    }


def report():
    import rtm_repair_memoseparate_data as prior
    from rtm_repair_memoquotaact_cases import build

    general = io.load(prior.DEST, PINS[7945])["general"]
    d = build()
    steps, task = schedule()
    return {
        "run": 8041,
        "registration": REG,
        "sources": [PINS[7945]],
        "arms": ARMS,
        "layout": "North training and south test cross transport, preference, reliability, historical result and four current modes. Hidden modes and permissions are not passed into the decoder. Weights normalized within site.",
    }, {**d, "general": general, "weight": population(d), "steps": steps, "task": task}


if __name__ == "__main__":
    io.save(DEST, *report())
