"""R8347. Audit a possibly damaged reply or spend the same check on a new state."""

import numpy as np
import rtm_repair_memotwintext_policy as text
from rtm_repair_memopair_support import table

h, io, PINS = text.h, text.io, text.PINS
REG = "2ad70bce5226a7431db6818de0d6033cab3a5e69"
NAMES = (
    "soft",
    "alwaysNew",
    "alwaysAudit",
    "conflict",
    "directSame",
    "directMean",
    "directQuery",
    "directChar",
    "directAlwaysAudit",
    "directAlwaysNew",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwinaudit-{label}.json"


DEST = file(8347, "policy")


def choose(score, gate):
    """Compare the value of correcting a flip against splitting the agreeing pair."""
    pair = gate["treeone"]
    logweight = np.where(pair[:, :, None, :], 8 * score[:, None], -np.inf)
    both = np.sort(logweight, axis=-1)[..., -2:]
    if not np.isfinite(both).all():
        raise ValueError("Two possible rules required")
    # P(flip)=1/4, P(correct)=3/4. Compare in log space.
    audit = both[:, ::-1, :, 1] - both[..., 0] > np.log(3.0)
    top = np.where(gate["treesupport"], score[:, 0], -np.inf).argmax(1)
    conflict = table()[top, gate["treechoice"]][:, None] != np.arange(2)
    none = np.zeros_like(conflict)
    return np.concatenate(
        (
            np.stack((audit[..., 0], none, ~none, conflict), axis=-1),
            audit,
            np.stack((~none, none), axis=-1),
        ),
        axis=-1,
    )


def freeze(gate, t, j):
    row = (gate["states"] != gate["treechoice"][:, None]).argmax(1)
    score = t["scores"][j, np.arange(128), row, :4]
    audit = choose(score, gate)
    # A repeat overwrites the first receipt. Its original value never enters
    # the repeated branch's predictions. A fresh question uses both answers.
    single = t["actions"][j][..., [0, 0, 0, 0, 6, 7, 8, 9, 6, 6]]
    direct = table()[gate["treeresolved"][..., None], gate["states"][:, None, None, :]]
    novel = np.concatenate(
        (
            np.repeat(gate["two"][j, ..., None], 4, -1),
            np.repeat(direct[..., None].astype(bool), 6, -1),
        ),
        axis=-1,
    )
    actions = np.where(audit[:, :, None, None, :], single[:, None], novel)
    return {"audit": audit, "actions": actions}


def report():
    a = io.load(h.DEST, PINS[8335])
    t = io.load(text.DEST, PINS[8338])
    return {
        "run": 8347,
        "registration": REG,
        "sources": [PINS[n] for n in (8335, 8338)],
        "arms": NAMES,
        "layout": "Predict for either delivered first bit and either observed last bit. If repeating, discard the original reply before predicting. No labels.",
    }, h.stack([freeze(a, t, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
