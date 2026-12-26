"""R8086. Disjoint service pairs, two independent audits and no reliability flag."""

import numpy as np
import rtm_prefix_locks as locks
import rtm_regex_alert as io

PINS = locks.PINS
REG = "30af07f19256dcd5d2cf8ad484ffc22673d41ae4"
SEED = 808601
MODELS = ("qwen", "gemma")
ARMS = (
    "slot",
    "off",
    "external",
    "noJoint",
    "noIndividuals",
    "flat",
    "flipPast",
    "restore",
)
CAPTURE_LAYOUT = "Five frozen text similarities and character cosine. Real public receipt bits only. Ordered predictions on southern requests by case and arm. Identical raw prompts for slot, off, projection and ablations."


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotopic-{label}.json"


DEST = file(8086, "data")


def schedule():
    rng = np.random.default_rng(SEED + 1)
    steps = []
    for _ in range(4):
        lane, amount = (rng.permutation(256).reshape(16, 16) for _ in range(2))
        for a, b in zip(lane, amount, strict=True):
            steps.extend([a, b])
    return np.array(steps), np.arange(128) % 2


def public(d):
    if (
        not (d["site"][:256] == "north").all()
        or not (d["site"][256:] == "south").all()
        or d["site"].shape != (512,)
    ):
        raise ValueError("Unexpected split")
    return {
        **{
            k: d[k].copy()
            for k in (
                "keys",
                "site",
                "preferred",
                "transport",
                "cards",
                "query",
                "steps",
                "task",
                "general",
            )
        },
        "train": d["target"][:256].copy(),
    }


def report():
    import rtm_repair_memoquotabatch_data as base
    from rtm_repair_memotopic_cases import build

    d = build(SEED)
    general = io.load(base.DEST, PINS[8062])["general"]
    steps, task = schedule()
    return {
        "run": 8086,
        "registration": REG,
        "sources": [PINS[8062]],
        "arms": ARMS,
        "seed": SEED,
        "layout": "North 32 and south 32 service pairs. Binary factors per group in order ambiguity, card order, query. Only north targets go to the training function.",
    }, {**d, "steps": steps, "task": task, "general": general}


if __name__ == "__main__":
    io.save(DEST, *report())
