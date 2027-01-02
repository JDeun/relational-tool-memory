"""Separate an accidental echo from fresh evidence by inverting the command."""

import json
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dunewoodlark as active
import rtm_repair_memodaydory_palesprucetern as fast
from rtm_repair_memodaydory_dunewoodlark import echo

SEEDS = range(207901001, 207901005)
base_world = echo.world
bayes = echo.response


def challenge(seed, n):
    tags, original, past, now, check = base_world(seed, n)

    def device(z, t, flag, y, environment):
        plain = fast.sensor.switch(z, t, flag, y, environment)
        reversed_port = original(z, t, 1 - flag, y, environment)

        def port(ids, actions):
            out = np.empty(len(ids), bool)
            left = actions == 0
            out[left] = plain(ids[left], actions[left])
            out[~left] = reversed_port(ids[~left], actions[~left])
            return out

        return port

    return tags, device, past, now, check


def reverse(u, flag, p, r):
    return bayes(u, 1 - flag, p, r)


def trial(seed, k, trained, r, n=256, select=active.design, tape=None):
    log = []
    extra = {}
    raw = echo.reviewed
    port = echo.sensors.audit

    def send(x, idx, actions):
        reply = port(x, idx, actions)
        flag = x.task.flag[idx]
        extra["profile"] = [
            int(((flag == i) & (reply == j) & (actions == 1)).sum())
            for i, j in product((0, 1), repeat=2)
        ]
        return reply

    score = echo.head.a.c.b.a.report

    def revise(*args):
        old, pred, ctrl, X, y = raw(*args)
        ctrl.update(active.versions(pred, old, X, y))
        extra["movement"] = int(np.rint(abs(ctrl["corrected"] - pred).sum() * 1e6))
        return old, pred, ctrl, X, y

    def compare(target, groups, pred, **kw):
        if "protected" in pred:
            np.testing.assert_array_equal(pred["undo"], pred["protected"])
            np.testing.assert_array_equal(pred["corrected"], pred["reapply"])
            extra["modified"] = int(
                np.count_nonzero(pred["corrected"] != pred["protected"])
            )
            extra["naive"] = int(np.count_nonzero(pred["naive"] != pred["protected"]))
        return score(target, groups, pred, **kw)

    with (
        patch.object(echo.sensors, "audit", send),
        patch.object(echo, "reviewed", revise),
        patch.object(echo.head.a.c.b.a, "report", compare),
        patch.object(echo, "response", reverse),
        patch.object(echo, "world", challenge),
        patch.object(fast.gate, "dispatch", fast.verified(log)),
    ):
        result = echo.trial(seed, k, trained, r, n, select, tape)
    info = result["info"]
    info["fusion"] = log
    info["profile"] = extra["profile"] + [
        extra["movement"],
        extra["modified"],
        extra["naive"],
    ]
    assert sum(extra["profile"]) == info["signals"][5]
    return result


def batch(seed):
    trained = fast.gate.a.c.fit(seed + 50)
    r = fast.sensor.learn(seed)
    return [
        list(fast.gate.d.WIDTH),
        [trial(seed + 100 * k, k, trained, r) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
