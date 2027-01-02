"""R8920. Route from observations before reading either model's output."""

import numpy as np
import rtm_repair_memodaystrength_data as data
import rtm_repair_memodaythin_data as thin


def choose(obs, group):
    a, b, out = obs["histories"].transpose(2, 0, 1)
    if a.shape != (64, 2) or (a == b).any() or not ((a == out) | (b == out)).all():
        raise ValueError("Expected two valid historical events")
    agree = (b == out)[:, 0] == (b == out)[:, 1]
    stable = (obs["changed"] == 0) & agree
    action = np.where(obs["calls"] == 1, 0, np.where(stable, 1, 2))
    np.testing.assert_array_equal(action, np.array([0, 2, 1])[group])
    return {"action": action, "quota": np.bincount(action, minlength=3)}


def report():
    return {
        "run": 8920,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8913, 8914)],
        "layout": "0 soft after checking, 1 hard if stable and agreed, 2 neutral otherwise. Each action applies to four requests.",
    }, choose(thin.read(8913), thin.read(8914)["group"])


if __name__ == "__main__":
    data.io.save(data.file(8920, "policy"), *report())
