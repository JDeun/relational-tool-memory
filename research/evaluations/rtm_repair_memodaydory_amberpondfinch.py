"""Scale the dependence update by the measured size of the verified residual."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base

SEEDS = range(424301001, 424301009)


def evidence(r):
    m = r[:, :10]
    residual = r[:, 10:30].reshape(len(r), 2, 10)
    size = (m[:, None, :] * residual.abs()).sum((1, 2)) * 2.0
    assert size.min() >= 0.0 and size.max() <= 1.0 + 1.0e-10
    return size.clamp_max(1.0)


def calibrated(r, size):
    trace = base.broadcast(r, size)
    trace[:, :, -1] = 4.0 * evidence(r)[:, None]
    return trace


def add_control(key, signal, u, w, small, full, pred):
    pred[key] = small(signal)
    pred["single_" + key] = full(u.unsqueeze(3) * w.unsqueeze(1), signal, single=True)


class Policy(base.Policy):
    name = "evidence_scale"

    def schedule(self, core, data, when, u, w, r, size):
        return calibrated(r, size), {}

    def controls(self, core, data, when, u, w, r, small, full, pred):
        add_control("constant", base.broadcast(r, 20), u, w, small, full, pred)
        weak = base.broadcast(r, 20)
        weak[:, :, -1] = 1.0
        add_control("quarter", weak, u, w, small, full, pred)
        opposite = base.broadcast(r, 20)
        opposite[:, :, -1] = 4.0 * (1.0 - evidence(r))[:, None]
        add_control("opposite", opposite, u, w, small, full, pred)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
