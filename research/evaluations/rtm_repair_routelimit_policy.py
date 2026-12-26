"""R7243. Fix the achievable action set and inspection distribution without answers."""

import numpy as np
import rtm_repair_gainpair_score as base
import rtm_repair_writevalue_policy as p

g, dev, io, PINS = p.g, p.dev, p.io, p.PINS
REG = "9e72cfd94d3bcb1547a896ea1cddc6286077b34d"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-routelimit-{label}.json"


DEST = file(7243, "policy")


def freeze(route, bank, grid, state, mass):
    if route.shape != (128, 2) or not np.array_equal(
        np.sort(route @ [2, 1]), np.repeat(np.arange(16), 8)
    ):
        raise ValueError("Invalid routing")
    slot = route @ [2, 1]
    w = base.weights(state, mass, 4)[0].mean(0)[slot].T / 128
    action = dev.use.routed(bank, grid).transpose(0, 1, 4, 2, 3)
    direct = np.concatenate((bank, grid), axis=2)[:, :, base.DIRECT].transpose(
        0, 1, 3, 2
    )
    return {"weight": w, "action": action, "direct": direct}


def inputs():
    data = io.load(g.src.DEST, PINS[7225])
    trial = io.load(g.DEST, PINS[7231])
    mass = io.load(dev.cal.file(7160, "score"), PINS[7160])["mass"][1]
    return (
        data["index"],
        trial["bank"],
        trial["grid"],
        trial["stopState"][..., 1, :],
        mass,
    )


def report():
    index, *rest = inputs()
    return {
        "run": 7243,
        "registration": REG,
        "sources": [PINS[n] for n in (7160, 7225, 7231)],
        "layout": "Weight per final receipt and question. Static direct votes and three actions with internal and 81 matched external votes. Only for retrospective bounds.",
    }, freeze(index[:, :2], *rest)


if __name__ == "__main__":
    io.save(DEST, *report())
