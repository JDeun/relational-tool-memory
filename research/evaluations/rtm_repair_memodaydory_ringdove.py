"""RINGDOVE. A hidden result and an unexecuted intervention are distinct."""

import json
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_weka as w
from rtm_repair_memodaydory_weka import b


def evolve(m, k):
    return [(2 - k) * z + k * m[i ^ 4] for i, z in enumerate(m)]


def run(k):
    n = old = changed = bad = hidden = skip = diff = 0
    mismatch = F(0)
    for i, x, y, r in product(range(1, 8), w.AXES, w.AXES, w.GAINS):
        weights = b.prior(i, x, y)
        no = w.plan(weights, r, 1)[0]
        hide = w.plan(evolve(weights, k), r, 1)[0]
        full = [w.plan(evolve(b.read(weights, r, 1, v), k), r, 1)[0] for v in b.SIG]
        previous = w.record(i, x, y, r, 1)["safe"]
        current = all(d == no for d in full)
        masked = all(d == hide for d in full)
        n += 1
        old += previous
        bad += previous and not current
        changed += no != hide
        hidden += masked
        skip += current
        diff += masked and not current
        mismatch += F(k, 2) * F(64 - x * y, 128)
    return {
        "k": k,
        "n": n,
        "previous": old,
        "naive_failure": bad,
        "same_no": skip,
        "same_hidden": hidden,
        "hidden_only": diff,
        "different": changed,
        "target_shift": str(mismatch / n),
    }


def study():
    return [run(k) for k in (0, 1, 2)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
