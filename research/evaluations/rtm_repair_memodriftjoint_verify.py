"""R8121. Check observation choices, real and noisy receipts and joint decisions."""

import numpy as np
import rtm_repair_memodriftjoint_policy as p
from rtm_repair_memodriftjoint_audit import verify
from rtm_repair_memodriftprobe_replay import replay


def check_history(d, h, z, env):
    initial, truth, regime, noise = env
    for expected, actual in (
        (initial, h["initial"]),
        (truth, z["truth"]),
        (regime, z["regime"]),
        (noise, z["noise"]),
    ):
        np.testing.assert_array_equal(expected, actual)
    choice = replay(initial, h)["choice"]
    actual = (truth[None] >> (1 - choice)) & 1
    fault = noise[np.arange(128)[:, None], np.arange(24), choice]
    old = d["keys"][256 + 16 * (np.arange(128)[:, None] // 4), 4 + 2 * choice]
    np.testing.assert_array_equal(h["receipts"], actual ^ old)
    np.testing.assert_array_equal(h["obs"], actual ^ fault)


def report(*, save=False):
    d = p.io.load(p.source.DEST, p.PINS[8104])
    y = p.io.load(p.source.file(8107, "policy"), p.PINS[8107])
    h = p.io.load(p.DEST, p.PINS[8119])
    z = p.io.load(p.file(8120, "score"), p.PINS[8120])
    check_history(d, h, z, p.env())
    result = verify(d, y, h, z)
    meta = {
        "run": 8121,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8104, 8107, 8119, 8120)],
        "layout": "Reconstruct policy and response paths, paired quantities from signs, provider comparisons and family maxima under the shifted law.",
    }
    if save:
        p.io.save(p.file(8121, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
