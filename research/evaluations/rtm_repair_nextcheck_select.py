"""R6702. Select one simple baseline and one new rule on R6688 only."""

import numpy as np
import rtm_repair_nextcheck_bank as src
import rtm_repair_nextcheck_online as online
from rtm_repair_drift_score import edge

io = src.io
PINS = src.PINS
DEST = src.file(6702, "select")


def payoff(world, action):
    mass = src.load(6441, "source-mass")
    topic = src.load(6596, "replica-score")["topic"]
    coeff = np.stack([edge(mass, h, topic[world["ticket"]]) for h in world["clean"]])
    return 0.61375 + 0.21375 * (action * coeff).mean(-1)


def report():
    old = src.load(6688, "retrust-stream")
    data = io.load(src.DEST, PINS[6701])
    for k in ("ticket", "observed", "selected"):
        np.testing.assert_array_equal(old[k], np.broadcast_to(old[k][0], old[k].shape))
    world = {
        "ticket": old["ticket"][0],
        "observed": old["observed"][0],
        "random": old["selected"][0],
        "damage": old["damage"],
        "clean": old["clean"],
    }
    u = online.decide(data, world)
    prior = src.load(6689, "retrust-predict")
    np.testing.assert_array_equal(u["selected"][0], old["selected"])
    np.testing.assert_array_equal(u["reply"][0], old["reply"])
    np.testing.assert_allclose(u["belief"][0], prior["p"][1], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(u["action"][:, 0], prior["action"][:, 1])
    reward = payoff(world, u["action"])
    score = reward[:, :, 1:].mean((0, 2, 3, 4))
    chosen = np.array([score[:4].argmax(), 4 + score[4:].argmax()])
    return {
        "run": 6702,
        "registration": src.REG,
        "rules": src.RULES,
        "sources": [PINS[n] for n in (6441, 6596, 6688, 6689, 6701)],
        "layout": "Development trajectories only. Mean of three changing environments with both readers weighted equally. Chosen indexes baseline first then candidate. Ordered checks and replies sufficient to reconstruct all pre-check beliefs.",
    }, {
        "reward": reward,
        "score": score,
        "chosen": chosen,
        **{k: u[k] for k in ("selected", "reply", "action")},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
