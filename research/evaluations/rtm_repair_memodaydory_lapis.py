"""LAPIS. Price a linkage marker provided before or after a repeat."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_zenith as z

SLOTS = {0: (0,), 7: (1, 2), 8: (3, 4)}
DEVICES = ("fresh", "original")
USES = {"now": 256, "next": 1024}
MU = 1_000_000


class Score(NamedTuple):
    hits: Q
    gross: Q
    prob7: Q
    prob8: Q
    marker: Q

    def net(self, c, n):
        return self.gross - Q(self.prob7 + self.prob8 + c * self.marker, 128 * n)


def channel(e, m):
    """Conditional marker mass in device order (fresh, original)."""
    right = (1 - m) * (1 - e)
    wrong = (1 - m) * e
    return {"0": (right, wrong), "1": (wrong, right), "missing": (m, m)}


def total(rows):
    return Score(*map(sum, zip(*rows, strict=True)))


def merge(outcomes):
    return tuple(total(group) for group in zip(*outcomes, strict=True))


def best(options, c, n):
    # The factor 1/2 for the device prior is common to all actions.
    return max(options, key=lambda i: sum(v.net(c, n) for v in options[i]))


def options(book, laws, start, likelihood, timing):
    """Use the same belief to act on both devices, then score separately."""
    weights = [sum(law[start]) * p for law, p in zip(laws, likelihood, strict=True)]
    values = {}
    for action, slots in SLOTS.items():
        mark = timing == "before" or (timing == "after" and action != 0)
        hits = [0, 0]
        gross = [0, 0]
        for slot in slots:
            pairs = [law[start + slot] for law in laws]
            up = sum(u * p for (u, _), p in zip(pairs, likelihood, strict=True))
            line = book.raw(
                Q(
                    up,
                    sum(
                        sum(pair) * p for pair, p in zip(pairs, likelihood, strict=True)
                    ),
                )
            )
            for j, (u, d) in enumerate(pairs):
                hits[j] += u * line[0] + d * line[4]
                gross[j] += u * line[3] + d * line[7]
        values[action] = tuple(
            Score(
                Q(p * hits[j], 128 * book.mass),
                Q(p * gross[j], 128 * book.mass),
                weights[j] * int(action == 7),
                weights[j] * int(action == 8),
                weights[j] * int(mark),
            )
            for j, p in enumerate(likelihood)
        )
    return values


def choose(branches, timing, c, n):
    if timing == "before":
        actions = {b: best(group, c, n) for b, group in branches.items()}
        selected = merge([branches[b][i] for b, i in actions.items()])
    else:
        # Select one position without seeing the marker or the new bit.
        combined = {i: merge([group[i] for group in branches.values()]) for i in SLOTS}
        i = best(combined, c, n)
        actions = {"fixed": i}
        selected = combined[i]
    return actions, selected


def describe(score, base, weight, c, n):
    probe = Q(score.prob7 + score.prob8, weight)
    mark = Q(score.marker, weight)
    net = Q(score.net(c, n), weight)
    return {
        "F": Q(score.hits, weight),
        "gross": Q(score.gross, weight),
        "net": net,
        "gain_mu": MU * (net - base),
        "probe": probe,
        "prob7": Q(score.prob7, weight),
        "prob8": Q(score.prob8, weight),
        "marker": mark,
        "probe_cost_mu": MU * probe / (128 * n),
        "marker_cost_mu": MU * mark * c / (128 * n),
    }


def profile(book, laws, timing, e, m, c, n, base):
    channels = channel(e, m) if timing != "plain" else {"none": (1, 1)}
    logs = []
    rows = []
    for start in range(0, 40, 5):
        branches = {
            b: options(book, laws, start, w, timing)
            for b, w in channels.items()
            if sum(w)
        }
        actions, selected = choose(branches, timing, c, n)
        logs.append(actions)
        rows.append(selected)
    scores = merge(rows)
    result = {
        name: describe(score, base, a.TOTAL, c, n)
        for name, score in zip(DEVICES, scores, strict=True)
    }
    result["both"] = describe(total(scores), base, 2 * a.TOTAL, c, n)
    result["actions"] = logs
    return result


def study():
    book = z.compile_book()
    worlds = a.laws()
    out = []
    for horizon, n in USES.items():
        laws = [worlds[key][horizon] for key in DEVICES]
        if laws[0][::5] != laws[1][::5]:
            raise ArithmeticError("marker leaks pretest information")
        base = a._score(book, laws[0], 0)["net"]
        plain = profile(book, laws, "plain", 0, 0, 0, n, base)
        for e, m, c in product(
            (Q(0), Q(1, 16), Q(1, 4), Q(1, 2)), (Q(0), Q(1, 4)), (Q(0), Q(1, 8))
        ):
            pre = profile(book, laws, "before", e, m, c, n, base)
            post = profile(book, laws, "after", e, m, c, n, base)
            if (
                not c
                and not pre["both"]["net"]
                >= post["both"]["net"]
                >= plain["both"]["net"]
                >= base
            ):
                raise ArithmeticError("free marker value")
            if (
                e == Q(1, 2)
                and not c
                and any(
                    row["both"]["net"] != plain["both"]["net"] for row in (pre, post)
                )
            ):
                raise ArithmeticError("independent marker")
            out.append(
                {
                    "horizon": horizon,
                    "N": n,
                    "e": e,
                    "m": m,
                    "c": c,
                    "base": base,
                    "plain": plain,
                    "before": pre,
                    "after": post,
                }
            )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
