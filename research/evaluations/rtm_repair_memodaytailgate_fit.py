"""R9497. Detect whether the report difference changes this question's answer."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytailpair_data as pair
from rtm_prefix_locks import PINS
from rtm_repair_memodayreflect_linear import fit

REG = "70947a36d7b89655cb42316b62fb3d1a9bdb008c"
NAMES = ("fit", "policy", "score", "verify")
ARMS = (
    "shift",
    "post",
    "offX",
    "linear",
    "avgX",
    "avgZ",
    "originalShift",
    "originalX",
    "originalZ",
    "old",
)


def file(n, label):
    if n not in range(9497, 9501) or label != NAMES[n - 9497]:
        raise ValueError("Unknown relevance stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytailgate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9497]), PINS[n])


def features(x):
    if x.ndim != 4 or x.shape[:3] != (2, 64, 4) or not np.isfinite(x).all():
        raise ValueError("Expected pairs in 16 bilingual contexts")
    a, b = x.astype(float)
    return np.abs(a - b)


def report():
    labels = pair.focus.labels(pair.focus.read(9267)["train_index"])
    y = np.where(labels[..., 0] != labels[..., 1], 1.0, -1.0)
    out = {}
    for i, k in enumerate("qg"):
        params = fit(features(pair.read(9484 + i)["x"]), y, "relevant")
        out.update({k + "_" + name: v for name, v in params.items()})
    return {
        "run": 9497,
        "registration": REG,
        "sources": [PINS[k] for k in (9267, 9484, 9485)],
        "layout": "Single unsigned layer-17 difference per training pair. Predict answer disagreement from 128 examples per language and backbone. Ridge 0.1 times width.",
    }, out


if __name__ == "__main__":
    io.save(file(9497, "fit"), *report())
