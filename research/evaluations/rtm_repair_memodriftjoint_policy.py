"""R8119. Constrain joint choices by the current estimate, not fixed opposition."""

import numpy as np
import rtm_repair_memodriftprobe_policy as probe
from rtm_repair_memodriftpair_policy import ARMS

source = probe.source
io, PINS = probe.io, probe.PINS
REG = "563af7f16979f44bf78248ac7afc6c75065d38a4"
SEED = 811901
METHODS = (*ARMS, *("joint_" + name for name in ARMS[:8]))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodriftjoint-{label}.json"


DEST = file(8119, "policy")


def env():
    return probe.generate(SEED, refresh=1 / 4, uniform=1 / 8, error=3 / 16)


def decisions(keys, amount, neural):
    if keys.shape != (512, 8) or not np.isin(keys, (0, 1)).all():
        raise ValueError("Expected 512 service records")
    if neural.shape != (2, 32, 4, 2, 8) or not np.isfinite(neural).all():
        raise ValueError("Expected eight pairs of signed quantity scores")
    if amount.shape != (2, 32, 4, 2, 19) or not np.isin(amount, (6, 7)).all():
        raise ValueError("Bad archived decisions")
    display = keys.reshape(32, 4, 2, 2, 8)
    bits = display[..., 4::2] ^ display[..., 5::2]
    signs = np.where(bits[..., 0] == bits[..., 1], 1, -1)
    if not (signs == signs[:, :, :1, :1]).all():
        raise ValueError("Reversing display changed the constraint")
    sign = signs[None, :, :, 0, 0, None]
    score = neural[:, :, :, 0] + sign * neural[:, :, :, 1]
    first = score > 0
    second = np.where(sign == 1, first, ~first)
    joint = 6 + np.stack((first, second), 3)
    return np.concatenate((amount, joint), -1)


def report():
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8104])
    y = io.load(source.file(8107, "policy"), PINS[8107])
    table = decisions(d["keys"][256:], y["amount"], y["neural"])
    h = probe.acquire(d, env(), accepts)
    return {
        "run": 8119,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8104], PINS[8107]],
        "methods": METHODS,
        "layout": "Frozen mapping on just the visible service state. Runtime state selection uses the original R8110 filter with no updated rates. All services are reused, all 128 simulation paths are new.",
    }, dict(**h, table=table)


if __name__ == "__main__":
    io.save(DEST, *report())
