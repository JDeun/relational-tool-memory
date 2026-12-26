"""R8200. Lock two equally priced audit sources before seeing any report."""

import numpy as np
import rtm_repair_memoauditroute_policy as previous
from rtm_repair_memoauditscope_env import world

io, PINS = previous.io, previous.PINS
REG = "1f1f407dc1722c4d4e419c0071407d38354cfe85"
STRATEGIES = ("matching", "outside", "abstain", "trust", "recent")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoauditscope-{label}.json"


DEST = file(8200, "policy")


def routes(inside, outside):
    x = previous.filter_source(inside)[1]
    y = previous.filter_source(outside)[1]
    return np.stack((x[..., 0], y[..., 0], x[..., 2], x[..., 1], x[..., 4]), axis=-1)


def plan(s):
    env = world(s)
    gate = routes(env["inside"], env["outside"])
    return dict(gate=gate, **{k: env[k] for k in ("order", "inside", "outside")})


def report():
    table = io.load(previous.DEST, PINS[8197])["actions"]
    panels = [plan(i) for i in range(2)]
    np.testing.assert_equal(panels[0]["gate"][..., 0], panels[0]["gate"][..., 1])
    np.testing.assert_equal(panels[0]["outside"], panels[1]["outside"])
    np.testing.assert_equal(panels[0]["order"], panels[1]["order"])
    return {
        "run": 8200,
        "registration": REG,
        "sources": [PINS[8197]],
        "seed": 820001,
        "strategies": STRATEGIES,
        "layout": "Each strategy uses one audit bit per eight reports at most. The same frozen decisions are used in both conditions.",
    }, dict(actions=table, **{k: np.stack([v[k] for v in panels]) for k in panels[0]})


if __name__ == "__main__":
    io.save(DEST, *report())
