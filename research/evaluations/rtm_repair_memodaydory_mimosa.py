"""MIMOSA. Separate event-link reliability from the frequency of physical flips."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_kochab as k
import rtm_repair_memodaydory_zenith as z

# Four units of (linked P, unlinked P, R). A and B share only alpha * eta.
WEIGHTS = {"A": (1, 0, 3), "B": (1, 2, 1)}
USES = {"now": 256, "next": 1024}
SLOTS = {"none": (0,), "7": (1, 2), "8": (3, 4)}
MU = 1_000_000


def _collapse(inputs, weights, width):
    """Drop the first five observations and retain the optional result as low bit."""
    rows = [[0, 0] for _ in range(8 * width)]
    for table, weight in zip(inputs, weights, strict=True):
        for w, (u, d) in enumerate(table):
            pair = rows[w % len(rows)]
            pair[0] += weight * u
            pair[1] += weight * d
    return list(map(tuple, rows))


def laws():
    out = {env: {h: [None] * 40 for h in USES} for env in WEIGHTS}
    for index, slots in zip((None, 6, 7), SLOTS.values(), strict=True):
        linked = k.distribution(index)
        fresh = k.distribution(index, True)
        for h in USES:
            assert linked["R"][h] == fresh["R"][h]
            inputs = linked["P"][h], fresh["P"][h], linked["R"][h]
            for env, weights in WEIGHTS.items():
                rows = _collapse(inputs, weights, len(slots))
                for w, pair in enumerate(rows):
                    history, result = divmod(w, len(slots))
                    factor = 50 if index is None else 1
                    out[env][h][5 * history + slots[result]] = tuple(
                        factor * x for x in pair
                    )
    for h in USES:
        for env in out.values():
            for i in range(0, 40, 5):
                for slot in (1, 3):
                    assert (
                        tuple(
                            map(
                                sum,
                                zip(
                                    env[h][i + slot], env[h][i + slot + 1], strict=True
                                ),
                            )
                        )
                        == env[h][i]
                    )
        assert list(map(sum, out["A"][h])) == list(map(sum, out["B"][h]))
    return out


def _different(a, b, slots):
    total = opposite = count = gap = variation = 0
    for i in range(0, len(a), 5):
        for slot in slots:
            u, d = a[i + slot]
            v, e = b[i + slot]
            total += u + d
            variation += abs((u + d) - (v + e))
            gap += abs(u - v)
            if (u >= d) != (v >= e):
                opposite += u + d
                count += 1
    return {
        "tv": Q(variation, 2 * total),
        "count": count,
        "mass": Q(opposite, total),
        "mean_abs_U": Q(gap, total),
    }


def _value(book, assumed, truth):
    a, b = assumed
    u, d = truth
    row = book.raw(Q(a, a + b))
    return (u * row[3] + d * row[7], u * row[0] + d * row[4], u if a >= b else d)


def _policy(book, assumed, n):
    policy = []
    for i in range(0, len(assumed), 5):
        values = [_value(book, pair, pair)[0] for pair in assumed[i : i + 5]]
        charge = sum(assumed[i]) * book.mass

        scores = {
            action: n * sum(values[j] for j in slots)
            - (charge if action != "none" else 0)
            for action, slots in SLOTS.items()
        }
        policy.append(max(SLOTS, key=scores.__getitem__))
    return policy


def _evaluate(book, assumed, truth, policy, n):
    total = net = hits = cause = paid = 0
    for w, action in enumerate(policy):
        i = 5 * w
        weight = sum(truth[i])
        total += weight
        if action != "none":
            paid += weight
        for j in SLOTS[action]:
            v, h, c = _value(book, assumed[i + j], truth[i + j])
            net += v
            hits += h
            cause += c
    prob = Q(paid, total)
    cost = prob / (128 * n)
    scale = 128 * total * book.mass
    return {
        "actions": policy,
        "F": Q(hits, scale),
        "cause": Q(cause, total),
        "net": Q(net, scale) - cost,
        "probe": prob,
        "cost_mu": cost * MU,
    }


def _compare(book, truth, other, n):
    result = {}
    for key in (*SLOTS, "optional"):
        data = {}
        for label, assumed in (("own", truth), ("wrong", other)):
            policy = _policy(book, assumed, n) if key == "optional" else [key] * 8
            data[label] = _evaluate(book, assumed, truth, policy, n)
        data["loss_mu"] = (data["own"]["net"] - data["wrong"]["net"]) * MU
        assert data["loss_mu"] >= 0
        result[key] = data
    assert result["optional"]["own"]["net"] == max(
        r["own"]["net"] for r in result.values()
    )
    return result


def study():
    tables = laws()
    book = z.compile_book()
    result = {}
    for h, n in USES.items():
        a, b = tables["A"][h], tables["B"][h]
        result[h] = {
            "disagreement": {
                key: _different(a, b, slots) for key, slots in SLOTS.items()
            },
            "A": _compare(book, a, b, n),
            "B": _compare(book, b, a, n),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
