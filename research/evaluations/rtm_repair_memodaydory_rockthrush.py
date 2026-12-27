"""ROCKTHRUSH. Compare repairing the ledger with an independently routed world."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_dwarfkingfisher as d

EDITS = (0, 2, 4, 6)


def replay(log, edit):
    p = d.P
    result = []
    for i, (y, z) in enumerate(log):
        p, _, answer, q = d.branch(p, -y if i == edit else y, z)
        result.append((p, answer, q))
    return tuple(result)


def logs(plan, edit):
    def node(t, p, actual, left, log):
        if t == plan.n:
            yield log, actual
            return
        for y in d.Y:
            bad = -y if t == edit else y
            take = plan.policy[t, p, left, bad]
            for z in d.Y if take else (0,):
                yield from node(
                    t + 1,
                    d.branch(p, bad, z)[0],
                    d.branch(actual, y, z)[0],
                    left - take,
                    log + ((y, z),),
                )

    return node(0, d.P, d.P, plan.budget, ())


def compare(plan, edit):
    n = plan.n
    denom = d.SCALE**n
    stats = dict.fromkeys(
        (
            "raw",
            "fixed",
            "clean",
            "different",
            "missing",
            "redundant",
            "edits",
            "checks",
            "mass",
        ),
        0,
    )

    def node(t, true, dirty, fixed, clean, x, y, before, after, local, reference, log):
        if t == n:
            weight = sum(true)
            stats["mass"] += weight
            stats["different"] += weight * (before != after)
            stats["missing"] += weight * (after & ~before).bit_count()
            stats["redundant"] += weight * (before & ~after).bit_count()
            stats["checks"] += weight * before.bit_count()
            for i, ref in (
                (edit, local),
                (None, reference),
                (edit, local),
                (None, reference),
            ):
                assert replay(log, i) == ref
            return
        for obs in d.Y:
            noisy = -obs if t == edit else obs
            a = plan.policy[t, dirty, x, noisy]
            b = plan.policy[t, clean, y, obs]
            for z in d.Y if a or b else (0,):
                nxt, ok, correct, q = d.branch(true, obs, z)
                pn, _, bad, bq = d.branch(dirty, noisy, z * a)
                fn, _, answer, fq = d.branch(fixed, obs, z * a)
                cn, _, other, _ = d.branch(clean, obs, z * b)
                factor = 16 * d.SCALE ** (n - 1 - t)
                for k, v in (("raw", bad), ("fixed", answer), ("clean", other)):
                    stats[k] += factor * (ok if v == correct else sum(q) - ok)
                stats["edits"] += factor * sum(q) * (bad != answer)
                node(
                    t + 1,
                    nxt,
                    pn,
                    fn,
                    cn,
                    x - a,
                    y - b,
                    before | (a << t),
                    after | (b << t),
                    local + ((pn, bad, bq),),
                    reference + ((fn, answer, fq),),
                    log + ((obs, z * a),),
                )

    node(0, d.P, d.P, d.P, d.P, plan.budget, plan.budget, 0, 0, (), (), ())
    assert stats["mass"] == denom and Q(stats["clean"], denom) == plan.correct
    assert (
        Q(stats["checks"] + stats["missing"] - stats["redundant"], denom) == plan.count
    )
    return {k: str(Q(v, denom)) for k, v in stats.items()}


def study():
    plan = d.Plan()
    return {str(k + 1): compare(plan, k) for k in EDITS}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
