"""R9003. New matched worlds for testing disagreement between own and peer probes."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypriority_data as orig
from rtm_prefix_locks import PINS

labels = orig.labels

REG = "18a0ee568418df587f82d58608beea55918c45d0"
NAMES = ("data", "policy", "score", "verify")
ARMS = ("learned", "off", "protect", "half", "mixture", "oracle", "direct90")


def file(n, label):
    if n not in range(9003, 9007) or NAMES[n - 9003] != label:
        raise ValueError("Invalid protection stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayvetopeer-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9003]), PINS[n])


def report():
    obs = orig.sample(512, 900301, 3)
    old = orig.read(8998)
    if np.unique(np.r_[old["train_seeds"], old["seeds"], obs["seeds"]]).size != 1792:
        raise ValueError("Repeated seed")
    return {
        "run": 9003,
        "registration": REG,
        "sources": [PINS[8998]],
        "seeds": [900301, 900302, 900303],
        "layout": "512 new worlds with matched probes. No targets or hidden preferences.",
    }, obs


if __name__ == "__main__":
    io.save(file(9003, "data"), *report())
