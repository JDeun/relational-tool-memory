"""Keep the learned signs of the three observed settings when estimating X."""

import json

import rtm_repair_memodaydory_windrose as w
import torch
from rtm_repair_memodaydory_deckread import law

SEEDS = range(1552101, 1552105)


def mask(d):
    r = d.code.clone()
    r[:, 3] = 0.0
    return d._replace(code=r)


@torch.no_grad()
def trial(seed):
    net = w.fit.network(seed)
    scenes = law.scene(seed, 0, ordinary=True)
    oof, folds, c = w.fit.maps(scenes)
    d, y = w.dataset(net, seed, scenes, c, oof, folds)
    other = seed + 10000000
    a, b = w.dataset(net, other, law.scene(other, 0, ordinary=True), c)
    for key in (*w.HEADS, "full"):
        kind = "internal" if key == "full" else key
        train, calib = (d, a) if key == "full" else (mask(d), mask(a))
        theta = c[key] = w.learn(net, train, y, kind)
        q = w.predict(net, calib, theta, kind)
        c[key + "Alpha"], c[key + "Losses"] = w.calibrate(calib.mass, q, calib.index, b)
    if not all(torch.isfinite(x).all() for x in c.values()):
        raise ArithmeticError("Nonfinite parameters")
    return {k: x.tolist() for k, x in c.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({s: trial(s) for s in SEEDS}, sort_keys=True, allow_nan=False))
