"""SNOWPETREL. Optimize per-device alarm utility under an exact audit budget."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_snowpartridge as s
from rtm_repair_memodaydory_snowpartridge import d


class Detector:
    def __init__(self, reward, n=8, budget=2):
        self.policy = {}
        self.n = n
        self.budget = budget
        self.reward = reward
        good, alarm = self.solve(0, d.P, budget)
        self.correct = Q(good, d.SCALE**n)
        self.count = budget
        self.alarm = Q(alarm, d.SCALE**n)

    def solve(self, t, p, b):
        if t == self.n:
            assert b == 0
            return 0, 0
        good = utility = 0
        actions = (1,) if b == self.n - t else ((0, 1) if b else (0,))
        factor = 16 * d.SCALE ** (self.n - t - 1)
        for y in d.Y:
            best = None
            for a in actions:
                ok = bonus = 0
                for z in d.Y if a else (0,):
                    nxt, hit, _, (v, w, u) = d.branch(p, y, z)
                    future, extra = self.solve(t + 1, nxt, b - a)
                    ok += factor * hit + future
                    bonus += factor * max(0, w + u - 3 * v) + extra
                value = 8 * ok + self.reward * bonus
                if best is None or value > best[0]:
                    best = (value, ok, bonus, a)
            _, x, j, ask = best
            good += x
            utility += j
            self.policy[t, p, b, y] = ask
        return good, utility


def study():
    periodic = s.report(d.Plan(schedule=(4, 8)))
    ref = periodic["overall"]
    out = {}
    for weight in (0, 1, 4, 16):
        detector = Detector(weight)
        row = s.report(detector)
        row["bonus"] = str(detector.alarm)
        z = row["overall"]
        row["win"] = Q(z["correct"]) > Q(ref["correct"]) and all(
            Q(z[k]) < Q(ref[k]) for k in ("early", "miss", "delay")
        )
        out[str(weight)] = row
    return {
        "periodic": periodic,
        "test": out,
        "passed": any(v["win"] for v in out.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
