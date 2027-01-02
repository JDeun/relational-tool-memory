"""R9514. Supplement unsigned layer-17 differences with terminal ones."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytailpair_data as pair
from rtm_prefix_locks import PINS
from rtm_repair_memodayreflect_linear import fit
from rtm_repair_memodaytailgate_fit import features

REG = "8284bb687bb1d70d4ea78ae56e182fd01ba8823a"
NAMES = ("fit", "policy", "score", "verify")
ARMS = ("shift", "linear", "avgX", "avgZ")
GATES = ("original", "expanded", "open", "closed", "randomOriginal", "randomExpanded")


def file(n, label):
    if n not in range(9514, 9518) or label != NAMES[n - 9514]:
        raise ValueError("Unknown selection stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytailselect-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9514]), PINS[n])


def expand(bank):
    return np.concatenate([features(bank[k]) for k in ("x", "h")], axis=-1)


def report():
    labels = pair.focus.labels(pair.focus.read(9267)["train_index"])
    y = np.where(labels[..., 0] != labels[..., 1], 1.0, -1.0)
    out = {}
    for i, k in enumerate("qg"):
        params = fit(expand(pair.read(9484 + i)), y, "relevant")
        out.update({k + "_" + name: v for name, v in params.items()})
    return {
        "run": 9514,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9484, 9485)],
        "layout": "R9497 with absolute x differences followed by absolute h differences. No other changes to fitting.",
    }, out


if __name__ == "__main__":
    io.save(file(9514, "fit"), *report())
