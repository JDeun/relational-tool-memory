"""SONGTHRUSH. Correct a dependent audit likelihood in planning and prediction."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_grassowl as r
from rtm_repair_memodaydory_barnowl import objective
from rtm_repair_memodaydory_grassowl import d, g


class Aware:
    def __init__(self, n=8, budget=2):
        self.policy = {}
        self.n = n
        self.den = 16384
        self.stats = self.plan((), d.P, d.P, False, budget)

    def plan(self, path, p, u, seen, b):
        t = len(path)
        if t == self.n:
            assert not b
            return (0,) * 4
        choices = (1,) if self.n - t == b else ((0, 1) if b else (0,))
        scale = 16 * self.den ** (self.n - 1 - t)
        total = [0] * 4
        for y in d.Y:
            best = None
            for a in choices:
                vals = [0] * 4
                for z in d.Y if a else (0,):
                    q, num = r.emitted(p, y, z, True)
                    rest, _ = r.emitted(u, y, z, True)
                    alert = 4 * q[0] <= sum(q)
                    if alert:
                        rest = (rest[0], 0, 0)
                    delayed = sum(rest[1:])
                    now = (
                        (sum(q) + abs(num)) // 2,
                        q[0] * (alert and not seen),
                        delayed * (t + 1 == self.n),
                        delayed,
                    )
                    future = self.plan(
                        path + ((y, z),),
                        g.transition(q),
                        g.transition(rest),
                        seen or alert,
                        b - a,
                    )
                    for j in range(4):
                        vals[j] += scale * now[j] + future[j]
                value = objective(vals, (16, 8))
                if best is None or value > best[0]:
                    best = (value, vals, a)
            _, v, ask = best
            self.policy[path, y] = ask
            for j in range(4):
                total[j] += v[j]
        return total


def study():
    aware = Aware()
    test = {}
    for name, policy in {**r.policies(), "joint": aware.policy, "current": ()}.items():
        for trained in (
            (False, True)
            if name in ("monitor", "fixed", "periodic")
            else (name == "joint",)
        ):
            rows = r.paths(policy, copy=True, aware=trained)
            v = r.aggregate(rows, Q(1, 8), Q(1, 2))
            groups = ("skipped", "agree", "disagree")
            v["mse"] = str(sum(Q(v[k + "_loss"]) for k in groups) / 8)
            for k in groups:
                n = Q(v[k + "_n"])
                if n:
                    v[k + "_mse"] = str(Q(v[k + "_loss"]) / n)
            test[name + ("-aware" if trained else "-blind")] = v
    final = g.conditional([Q(x, aware.den**aware.n) for x in aware.stats])
    assert all(test["joint-aware"][k] == v for k, v in final.items())
    test["free_report_only"] = {"correct": "6", "mse": "3/4"}
    return test


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
