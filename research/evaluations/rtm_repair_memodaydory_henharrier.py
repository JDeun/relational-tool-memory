"""HENHARRIER. Preserve each terminal posterior and verify it by latent path sums."""

import json
from fractions import Fraction as Q
from functools import lru_cache
from math import gcd, prod

import rtm_repair_memodaydory_rockthrush as r
from rtm_repair_memodaydory_rockthrush import d


@lru_cache(None)
def path_sum(record):
    n = len(record)
    # Sum over no change or one absorbing change at any of n-1 boundaries.
    weights = [0, 0, 0]
    lik = [
        [
            sum(
                (4 + 3 * s * e) * (2 + y * e) * (4 + 3 * z * e if z else 8)
                for e in (-1, 1)
            )
            for y, z in record
        ]
        for s in (1, 0, -1)
    ]
    weights[0] = 14 ** (n - 1) * prod(lik[0])
    for start in range(1, n):
        prior = 14 ** (start - 1) * 16 ** (n - start - 1)
        for index in (1, 2):
            weights[index] += prior * prod(lik[0][:start]) * prod(lik[index][start:])
    return tuple(weights)


def alternatives(plan, log):
    def visit(t, p, left, record, answers):
        y, z = log[t]
        take = plan.policy[t, p, left, y]
        choices = (z,) if z else (-1, 1)
        for actual in choices if take else (0,):
            nxt, _, sign, posterior = d.branch(p, y, actual)
            seq = record + ((y, actual),)
            out = answers + (sign,)
            if t + 1 == len(log):
                assert path_sum(seq) == posterior
                norm = gcd(*posterior)
                yield (
                    tuple(bool(v) for _, v in seq),
                    out,
                    tuple(v // norm for v in posterior),
                )
            else:
                yield from visit(t + 1, nxt, left - take, seq, out)

    return tuple(visit(0, d.P, plan.budget, (), ()))


def recover(plan, edit):
    counts = dict.fromkeys(
        (
            "different",
            "answers",
            "state",
            "all",
            "with_missing",
            "ambiguous_state_only",
        ),
        0,
    )
    histogram = {}
    total = 0
    for log, p in r.logs(plan, edit):
        weight = sum(p)
        assert 16 * sum(path_sum(log)) == weight
        total += weight
        observed = tuple(bool(v) for _, v in log)
        options = alternatives(plan, log)
        actions, answers, states = map(set, zip(*options, strict=True))
        histogram_key = ",".join(str(len(x)) for x in (actions, answers, states))
        histogram[histogram_key] = histogram.get(histogram_key, 0) + weight
        counts["different"] += weight * (actions != {observed})
        counts["answers"] += weight * (len(answers) == 1)
        counts["state"] += weight * (len(states) == 1)
        counts["all"] += weight * (len(set(options)) == 1)
        counts["with_missing"] += weight * any(
            any(a and not o for a, o in zip(seq, observed, strict=True))
            for seq in actions
        )
        counts["ambiguous_state_only"] += weight * (
            len(answers) == 1 and len(states) > 1
        )
    assert total == d.SCALE**plan.n
    return {
        "histogram": {k: str(Q(v, total)) for k, v in histogram.items()},
        **{k: str(Q(v, total)) for k, v in counts.items()},
    }


def study():
    out = {}
    for price in (1, 4):
        plan = d.Plan(price)
        out[str(price)] = {str(edit + 1): recover(plan, edit) for edit in r.EDITS}
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
