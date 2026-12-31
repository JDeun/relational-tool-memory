"""Compare the expected and least favorable verification gain at a fixed forecast."""

import json
from typing import ClassVar

import numpy as np
import rtm_repair_memodaydory_oakhillsiskin as a
from rtm_repair_memodaydory_copperbluffkite import Covariance

SEEDS = range(348701001, 348701009)


def reduction(p, after, true):
    # Hold the actual reader fixed, varying the distribution of truth only.
    eye = np.eye(4)
    literal = true @ (((p - eye) ** 2).sum(1) - ((after - eye) ** 2).sum(1))
    delta = after - p
    expanded = delta @ (2 * (true - p) - delta)
    assert abs(expanded - literal) < 1.0e-10
    return expanded


def robust(snapshot, mask, regular, menus):
    state, w = snapshot
    p = np.asarray(a.before(snapshot, mask, regular))
    z, _ = a.answer(state, mask, *regular)
    weights = np.array([w, 1 - w]) * z
    weights /= weights.sum()
    record = a.evaluate(snapshot, mask, regular, menus)
    assert abs(weights[0] - record["base"]) < 1.0e-10
    worst = []
    benefits = []
    for j, menu in enumerate(menus):
        estimate = np.zeros(2)
        probability = np.zeros(2)
        for bit, (ev, tab) in enumerate(menu):
            l, joint = a.answer(state, mask, ev, tab)
            for h in range(2):
                if l[h] == 0 or weights[h] == 0:
                    continue
                after = np.array(record["menus"][j][3][bit][1])
                true = joint[h] / l[h]
                assert abs(true.sum() - 1) < 1.0e-10
                probability[h] += l[h] / z[h]
                estimate[h] += (l[h] / z[h]) * reduction(p, after, true)
        assert all(abs(x - 1.0) < 1.0e-10 for x in probability[weights > 0])
        minimum = float(min(estimate[weights > 0]))
        gain = record["menus"][j][7]
        assert minimum <= gain + 1.0e-10 and abs(weights @ estimate - gain) < 1.0e-10
        benefits.append(
            [
                float(x) if u > 0 else None
                for x, u in zip(estimate, weights, strict=True)
            ]
        )
        worst.append(minimum)
    return worst, benefits


class Conservative(Covariance):
    rules: ClassVar = {**Covariance.rules, "covar": ("trust", 3, "memory", 3)}
    extra = (*Covariance.extra, "worst", "expected")

    def project(self, s, mask, regular, menus, parts, core, signs, gamma):
        table = super().project(s, mask, regular, menus, parts, core, signs, gamma)
        table["future"] = [[f, nf, f, h] for h, _, f, nf in table["future"]]
        table["worst"], table["benefits"] = robust(s, mask, regular, menus)
        return table

    def features(self, table, t, index):
        x = super().features(table, t, index)
        if index in (0, 1, None):
            x[:, 2] = table["worst"]
        return x

    def choices(self, tables, t, old, learned):
        actions = super().choices(tables, t, old, learned)
        main = tables["trust"]
        actions["worst"] = a.decide(main, np.array(main["worst"]))
        actions["expected"] = a.decide(main, np.array([v[7] for v in main["menus"]]))
        return actions


def study(seeds):
    return a.study(seeds, Conservative())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
