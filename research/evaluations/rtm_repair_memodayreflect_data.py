"""R9117. Disjoint old reports for the early axis and for the signed reader."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayanchorvote_data as old
import rtm_repair_memodaytenantflip_data as first
from rtm_prefix_locks import PINS

REG = "8f34c94edca76a0d9a19cc6aef1d0c8f4054240d"
NAMES = ("data", "train", "fit", "qwen", "policy", "score", "verify")
ARMS = (
    "internal",
    "erased",
    "bypass",
    "sameHeadBypass",
    "signedInternal",
    "axis",
    "direct16",
    "direct17",
    "joint",
)


def file(n, label):
    if n not in range(9117, 9124) or NAMES[n - 9117] != label:
        raise ValueError("Invalid stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreflect-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9117]), PINS[n])


def report():
    a, b = old.read(9064), first.read(9075)
    rows = {k: np.stack([a[k], b[k]]) for k in ("questions", "reports")}
    if len(set(rows["reports"].flat)) != 512:
        raise ValueError("Duplicate training document")
    return {
        "run": 9117,
        "registration": REG,
        "sources": [PINS[9064], PINS[9075]],
        "layout": "A and B, policy-language, four reports. A learns one reflection axis per language. B learns the decoder on signed responses.",
    }, rows | {"labels": np.stack([old.labels(), first.labels()])}


if __name__ == "__main__":
    io.save(file(9117, "data"), *report())
