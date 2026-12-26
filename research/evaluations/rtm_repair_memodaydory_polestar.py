"""POLESTAR. Can a source audit locate a shared sign error?"""

import json
from collections import Counter
from fractions import Fraction as Q

import rtm_repair_memodaydory_twilight as t

# P(reports | sign entering independent channels), in units of 1/64.
LIKELIHOOD = {"++": (49, 1), "+-": (7, 7), "-+": (7, 7), "--": (1, 49)}
SCALE = 4 * 64
WORLDS = ("upstream", "downstream")
METHODS = ("known", "mixture", "opposite", "skip")


def branches(pair, reports):
    """Return (mass, A) for each possible source sign in each world.

    Upstream: the common flip affects the source itself. Downstream:
    the audit reveals the sign before that flip. Both reports always
    observe the post-flip sign through their respective channels.
    """
    p, n = LIKELIHOOD[reports]
    upstream = tuple(
        tuple(k * (3 * a + b) for a, b in zip(row, other, strict=True))
        for k, row, other in zip((p, n), pair, pair[::-1], strict=True)
    )
    downstream = tuple(
        tuple(k * a for a in row)
        for k, row in zip((3 * p + n, p + 3 * n), pair, strict=True)
    )
    if t.pool(upstream) != t.pool(downstream):
        raise ArithmeticError("observable laws differ")
    return upstream, downstream


def combine(left, right):
    # The common scale cancels in the policy. Keep both latent audit
    # outcomes separate when marginalizing the unknown cause.
    return tuple(t.pool((x, y)) for x, y in zip(left, right, strict=True))


def plans(up, down):
    return {
        "upstream": t.policy(up),
        "downstream": t.policy(down),
        "mixture": t.policy(combine(up, down)),
        "skip": (t.action(t.pool(up)),),
    }


def advantage(pair):
    """Expected gain from requiring an audit instead of forbidding it."""
    use = tuple(map(t.action, pair))
    row = t.pool(pair)
    skip = (t.action(row),)
    return Q(t.score(use, pair)[-1] - t.score(skip, pair)[-1], 128 * row[0])


def play(pair, plan):
    hit, probes, audits, net = t.score(plan, pair)
    # TWILIGHT charges for one contingent branch and the natural probe.
    # The pair of reports is always purchased here.
    return hit, probes, audits, net - t.pool(pair)[0]


def metrics(values, mass):
    hit, probes, audits, net = values
    if hit - probes - audits - mass != net:
        raise ArithmeticError("cost mismatch")
    return {
        "H": Q(hit, 128 * mass),
        "checks": Q(probes, mass),
        "audit": Q(audits, mass),
        "net": Q(net, 128 * mass),
    }


def audit_stats(bucket, total):
    mass = bucket["mass"]
    # The common marginal P(history,reports) weights the conditional TV.
    # Pooling signs and histories first instead measures only status + audit.
    tv = Q(bucket["distance"], mass)
    return {
        "probability": Q(mass, total),
        "audit_tv": tv,
        "cause_accuracy": (1 + tv) / 2,
        "pooled_tv": Q(abs(bucket["signed"]), mass),
        "audit_disagreement": Q(bucket["different"], mass),
        "only_upstream": Q(bucket["only_upstream"], mass),
        "only_downstream": Q(bucket["only_downstream"], mass),
        "plan_disagreement": Q(bucket["plans"], mass),
    }


def evaluate(histories, denominator):
    totals = {world: {key: [0] * 4 for key in METHODS} for world in WORLDS}
    buckets = {status: Counter() for status in ("agree", "disagree")}
    witnesses = {}
    total = denominator * SCALE
    cases = report_l1 = 0
    for hist, pair in histories:
        weight = 0
        for reports in LIKELIHOOD:
            up, down = branches(pair, reports)
            mass = t.pool(up)[0]
            report_l1 += abs(mass - t.pool(down)[0])
            if not mass:
                continue
            weight += mass
            cases += 1
            # Given the ideal sign and the two reports one can simulate
            # the intervening flip using only the channel law. Its value
            # as an audit cannot exceed that of observing the ideal sign.
            gains = dict(zip(WORLDS, (advantage(up), advantage(down)), strict=True))
            if gains["upstream"] > gains["downstream"]:
                raise ArithmeticError("source information order")
            choices = plans(up, down)
            status = "agree" if reports[0] == reports[1] else "disagree"
            bucket = buckets[status]
            diff = up[0][0] - down[0][0]
            bucket.update(mass=mass, distance=abs(diff), signed=diff)
            if choices["upstream"] != choices["downstream"]:
                bucket["plans"] += mass
            if len(choices["upstream"]) != len(choices["downstream"]):
                side = "upstream" if len(choices["upstream"]) == 2 else "downstream"
                bucket["different"] += mass
                bucket["only_" + side] += mass
                key = status + "_" + side
                if key not in witnesses or mass > witnesses[key]["mass"]:
                    witnesses[key] = {
                        "mass": mass,
                        "history": hist,
                        "reports": reports,
                        "probability": Q(mass, total),
                        "plans": choices,
                        "gain": gains,
                    }

            # A wrong belief affects both the audit and the action taken
            # after the audit. Grade the whole policy under the actual law.
            mix = combine(up, down)
            best_mix = play(mix, choices["mixture"])[-1]
            if any(play(mix, p)[-1] > best_mix for p in choices.values()):
                raise ArithmeticError("mixture policy")
            for world, actual, other in zip(
                WORLDS, (up, down), WORLDS[::-1], strict=True
            ):
                keys = (world, "mixture", other, "skip")
                best = play(actual, choices[world])[-1]
                for method, key in zip(METHODS, keys, strict=True):
                    result = play(actual, choices[key])
                    if result[-1] > best:
                        raise ArithmeticError("known policy")
                    for i, v in enumerate(result):
                        totals[world][method][i] += v
        if weight != SCALE * t.pool(pair)[0]:
            raise ArithmeticError("report mass")
    whole = Counter()
    for bucket in buckets.values():
        whole.update(bucket)
    if whole["mass"] != total or 32 * buckets["disagree"]["mass"] != 7 * total:
        raise ArithmeticError("observation law")
    for x in witnesses.values():
        del x["mass"]
    rows = [
        {"world": world, **{k: metrics(x, total) for k, x in block.items()}}
        for world, block in totals.items()
    ]
    if rows[0]["skip"] != rows[1]["skip"]:
        raise ArithmeticError("report-only score changed")
    mean = {
        method: {
            key: (rows[0][method][key] + rows[1][method][key]) / 2
            for key in rows[0][method]
        }
        for method in METHODS
    }
    return {
        "observations": cases,
        "report_tv": Q(report_l1, 2 * total),
        "status": {
            s: audit_stats(x, total) for s, x in {**buckets, "all": whole}.items()
        },
        "rows": rows,
        "mean": mean,
        "witnesses": witnesses,
    }


def study():
    bins, joint, _, scale = t.inputs()
    rows = t.data(bins, joint)
    histories = (
        (hist, pair)
        for (_, hist, _), pair in zip(t.d.histories(t.N), rows, strict=True)
    )
    return {
        "study": "POLESTAR",
        "kind": "F",
        "histograms": len(rows),
        "cost": t.COST,
        "units": "Net includes the mandatory pair, any audit and the natural probe. Audit TV averages the conditional distance given history and ordered reports. Pooled TV retains only agreement status before observing the audit. Cause accuracy assumes equal priors and a mandatory audit.",
        "decisions": "Audit disagreement compares known causes. Plan disagreement also counts different instructions after an audit. A single action skips the audit. Two actions branch on source +,-. Zero stops, +1 follows the natural report and -1 reverses it. Gain is conditional net with audit minus net without.",
        **evaluate(histories, len(bins) * scale ** (t.N + 2)),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
