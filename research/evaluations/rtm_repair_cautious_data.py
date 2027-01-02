"""R6773. Move R6735 instructions to development and freeze new bilingual pairs."""

import numpy as np
import rtm_repair_gatehold_data as previous
from rtm_repair_cautious_en import EN
from rtm_repair_cautious_ko import KO

io, PINS = previous.io, previous.PINS
REG = "984dc014fa147644b1fdf1314e10d677e8fc848a"
SEED = 677301


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-cautious-{label}.json"


DEST = file(6773, "data")


def report():
    z = io.load(previous.old.DEST, PINS[6672])
    known = io.load(previous.DEST, PINS[6735])
    rebuilt = previous.prepare(z)
    for k, v in known.items():
        np.testing.assert_array_equal(rebuilt[k], v)
    first = known["question"][known["trainIndex"]].reshape(2, 12, 2)
    second = known["question"][known["heldIndex"]]
    train = np.concatenate((first, second), axis=1)
    held = np.asarray((EN, KO))
    a = previous.render(z, train, held, SEED)
    if (
        len(set(a["question"])) != 136
        or a["ask"].shape != (136, 2)
        or set(held.flat) & set(known["question"])
    ):
        raise ValueError("Overlap or missing prompts")
    np.testing.assert_array_equal(
        a["question"][a["trainIndex"]].reshape(2, 20, 2), train
    )
    np.testing.assert_array_equal(a["question"][a["heldIndex"]], held)
    return {
        "run": 6773,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[6672], PINS[6735]],
        "layout": "80 development instructions (20 bilingual pairs), 32 independently written held instructions and 24 ordinary questions, shuffled. Only instruction wording changes relative to R6735. Capture each held style and role on all same-language bodies, each with both placements.",
    }, a


if __name__ == "__main__":
    io.save(DEST, *report())
