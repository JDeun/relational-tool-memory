"""PHACT. Value of calibrated versus categorical decisions on the two devices."""

import json
from fractions import Fraction as Q
from math import floor, fsum

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_menkar as d

N = 256
DEVICES = ("fresh", "original")


def mixture(one, two, p):
    left = p.denominator - p.numerator
    return tuple(left * x + p.numerator * y for x, y in zip(one, two, strict=True))


def choose(book, laws, p):
    joint = [mixture(x, y, p) for x, y in zip(*laws, strict=True)]
    rows = [book.raw(Q(u, u + v)) for u, v in joint]
    selected = []
    probes = 0
    for start in range(0, 40, 5):
        w = sum(joint[start])
        scores = []
        for slots in ((start,), (start + 1, start + 2), (start + 3, start + 4)):
            reward = sum(
                joint[i][0] * rows[i][3] + joint[i][1] * rows[i][7] for i in slots
            )
            scores.append((N * reward - (len(slots) - 1) * book.mass * w, slots))
        use = max(scores, key=lambda x: x[0])[1]
        if len(use) > 1:
            probes += sum(laws[0][start])
        selected.extend(use)
    return price(book, laws, selected, rows, probes)


def price(book, laws, selected, rows, probes):
    out = []
    for law in laws:
        total = sum(map(sum, law[::5]))
        if sum(sum(law[i]) for i in selected) != total:
            raise ArithmeticError("selection")

        def expected(j, law=law, total=total):
            return sum(
                law[i][0] * rows[i][j] + law[i][1] * rows[i][j + 4] for i in selected
            ) / (128 * book.mass * total)

        rate = probes / total
        out.append((expected(0), expected(3) - rate / (128 * N), rate))
    return out


def posterior(p, q, hard):
    if hard:
        return Q(int(q >= p))
    return Q(q) / (Q(p) + Q(q))


def mean(values):
    return tuple(fsum(x) / 2 for x in zip(*values, strict=True))


def profile(values, skip, ignore, n):
    result = {}
    for name, (hit, net, rate), no, ref in zip(
        (*DEVICES, "both"),
        (*values, mean(values)),
        (*skip, mean(skip)),
        (*ignore, mean(ignore)),
        strict=True,
    ):
        gain = net - ref[1]
        result[name] = {
            "F": hit,
            "net": net,
            "probe": rate,
            "over_skip_mu": 1e6 * (net - no[1]),
            "over_ignore_mu": 1e6 * gain,
            "first_use": floor(n / (128 * gain)) + 1 if gain > 1e-14 and n else None,
        }
    return result


def study():
    book = a.z.compile_book()
    worlds = a.laws()
    laws = [worlds[k]["now"] for k in DEVICES]
    if laws[0][::5] != laws[1][::5]:
        raise ArithmeticError("prior")
    lines = [book.raw(Q(u, u + v)) for u, v in laws[0]]
    skip = price(book, laws, range(0, 40, 5), lines, 0)
    ignore = choose(book, laws, Q(1, 2))
    extreme = [choose(book, laws, Q(i)) for i in (0, 1)]
    known = [extreme[i][i] for i in (0, 1)]
    out = {
        "known": profile(known, skip, ignore, 0),
        "ignore": profile(ignore, skip, ignore, 0),
        "skip": profile(skip, skip, ignore, 0),
    }
    for n in d.N:
        x, y = [d.pmf(n, int(d.DEN * q)) for q in d.disagreements()]
        pairs = list(zip(x, y, strict=True))
        for hard in (False, True):
            terms = []
            for p, q in pairs:
                if p + q == 0:
                    continue
                belief = posterior(p, q, hard)
                use = (
                    extreme[int(belief)]
                    if belief in (0, 1)
                    else choose(book, laws, belief)
                )
                terms.append(
                    [
                        [w * v for v in scores]
                        for w, scores in zip((p, q), use, strict=True)
                    ]
                )
            est = [
                tuple(map(fsum, zip(*row, strict=True)))
                for row in zip(*terms, strict=True)
            ]
            out[("hard" if hard else "soft") + str(n)] = profile(est, skip, ignore, n)
        soft = out["soft" + str(n)]["both"]["net"]
        if (
            soft + 1e-14
            < max(out["ignore"]["both"]["net"], out["hard" + str(n)]["both"]["net"])
            or soft > out["known"]["both"]["net"] + 1e-14
        ):
            raise ArithmeticError("value of information")
        out["residual" + str(n)] = [abs(fsum(mass) - 1) for mass in (x, y)]
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
