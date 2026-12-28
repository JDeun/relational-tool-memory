"""Split prior mass equally between directionality and its absence."""

import json

import numpy as np
import rtm_repair_memodaydory_wintercrake as l

SEEDS = range(90101001, 90101081)


def balance(sys):
    w = sys[0].copy()
    w[:2] = 0.25
    w[2:] *= 2
    assert abs(w.sum() - 1) < 1e-12
    return (w, *sys[1:])


def contrast(sys, bank, only):
    w, P, q, upper, tab = sys
    strongest = int(np.argmax(abs(q[0, :, 2] - q[0, :, 1])))
    visits = np.zeros(6, int)
    for i in range(11):
        if only or i % 2 == 0:
            j = strongest
        else:
            z = w[:, None, None] * q
            info = l.b.entropy(z.sum(0)) - w @ l.b.entropy(q)
            gains = (
                abs((z.reshape(len(w), -1).T @ P) @ tab)
                .sum(1)
                .reshape(6, 4)
                .sum(1)
                .round(13)
            )
            j = int(np.where(gains == gains.max(), info, -1.0).argmax())
        y = bank[visits[j], j]
        visits[j] += 1
        w = l.h.unit(w * q[:, j, y])
    u = w @ P
    return 22, u, float(w @ upper - abs(u @ tab).sum())


def plans(systems, bank):
    res = {}
    for key, raw in systems.items():
        sys = balance(raw)
        res[key + "decision_bound"] = contrast(sys, bank, False)
        res[key + "contrast"] = contrast(sys, bank, True)
        for method in ("cycle", "decision", "info"):
            seq = l.path(sys, bank, method)
            res[key + method + "_fixed"] = seq[10]
            if method == "cycle":
                res[key + "cycle_full"] = seq[23]
    return res


def study(seeds=SEEDS):
    return l.report([l.trial(s, plans) for s in seeds], seeds)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
