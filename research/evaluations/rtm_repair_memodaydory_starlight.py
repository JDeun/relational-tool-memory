"""STARLIGHT. Calibration with common-mode flips and independent originals."""

import json
from fractions import Fraction as Q
from math import ceil

import rtm_repair_memodaydory_twilight as t

AUDITS = (0, 1, 2, 4, 8, 16)
RATES = {"clean": Q(0), "shared": Q(1, 2)}
FIELDS = ("H", "checks", "verification", "net")


def copies(rate):
    """Ordered (++,+-,-+,--) probabilities. Both copies use the same flip."""
    out = [Q(0)] * 4
    for original in (0, 1):
        for flip, chance in enumerate((1 - rate, rate)):
            bit = original ^ flip
            out[2 * bit + bit] += chance / 2
    return tuple(out)


def posterior(n, detected):
    """A mismatch excludes clean. Otherwise the shared likelihood is 2^-n."""
    if n < 0 or (detected and not n):
        raise ValueError("impossible audit outcome")
    return Q(1, 2) if detected else Q(1, 2 * (1 + 2**n))


def mix(a, b, weight):
    return {k: (1 - weight) * a[k] + weight * b[k] for k in FIELDS}


def threshold(n, gain):
    """Minimum positive prediction counts for expected cost recovery."""
    if not n or gain <= 0:
        return {"recover": None, "profit": None}
    ratio = n * t.COST / gain
    return {"recover": ceil(ratio), "profit": int(ratio) + 1}


def evaluate(rows, denom, assumed):
    """Freeze decisions before evaluating each true transmission channel."""
    totals = {name: [0] * 4 for name in RATES}
    for pair in rows:
        plan = t.policy(t.transmit(pair, assumed))
        for name, actual in RATES.items():
            result = t.score(plan, t.transmit(pair, actual))
            for i, x in enumerate(result):
                totals[name][i] += x
    output = {}
    for name, (h, checks, v, net) in totals.items():
        mass = denom * RATES[name].denominator
        if net != h - checks - v:
            raise ArithmeticError("cost mismatch")
        output[name] = {
            "H": Q(h, 128 * mass),
            "checks": Q(checks, mass),
            "verification": Q(v, mass),
            "net": Q(net, 128 * mass),
        }
    return output


def study():
    law = {name: copies(rate) for name, rate in RATES.items()}
    if law["clean"] != law["shared"] or sum(law["clean"]) != 1:
        raise ArithmeticError("copy law")
    bins, joint, _, scale = t.inputs()
    rows = t.data(bins, joint)
    denom = len(bins) * scale ** (t.N + 2)
    if sum(t.pool(pair)[0] for pair in rows) != denom:
        raise ArithmeticError("prior normalization")
    oracle = {k: evaluate(rows, denom, r)[k] for k, r in RATES.items()}
    oracle["mean"] = mix(oracle["clean"], oracle["shared"], Q(1, 2))
    if oracle["shared"]["verification"]:
        raise ArithmeticError("uninformative channel")
    results = []
    for n in AUDITS:
        rate = posterior(n, False)
        undetected = evaluate(rows, denom, rate)
        failure = 1 - Q(1, 2**n)
        # Any mismatch identifies the shared channel. Under clean it cannot occur.
        clean = undetected["clean"]
        shared = mix(undetected["shared"], oracle["shared"], failure)
        stats = {"clean": clean, "shared": shared, "mean": mix(clean, shared, Q(1, 2))}
        if n and stats["mean"]["net"] < results[-1]["mean"]["net"]:
            raise ArithmeticError("negative value of additional information")
        row = {
            "audits": n,
            "fee": n * t.COST,
            "detection_probability": failure / 2,
            "r_given_no_detection": rate,
            "r_given_detection": posterior(n, True) if n else None,
        }
        for name, value in stats.items():
            if value["net"] > oracle[name]["net"]:
                raise ArithmeticError("oracle bound")
            gain = value["net"] - results[0][name]["net"] if n else Q(0)
            row[name] = {
                **value,
                "gain_vs_zero": gain,
                **threshold(n, gain),
            }
        results.append(row)
    return {
        "study": "STARLIGHT",
        "kind": "F",
        "histograms": len(rows),
        "hypotheses": len(bins),
        "copy_order": ["++", "+-", "-+", "--"],
        "copy_law": law,
        "copy_tv": sum(
            abs(x - y) for x, y in zip(law["clean"], law["shared"], strict=True)
        )
        / 2,
        "prior_shared": Q(1, 2),
        "known": oracle,
        "cost": t.COST,
        "units": "Net includes verification and natural probes only. Compare n paid audits against no audits for repeated independent predictions sharing only the channel. Recover means nonnegative expected gain after fees. Profit means strictly positive. Null denotes zero audits or no positive per-prediction gain.",
        "rows": results,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
