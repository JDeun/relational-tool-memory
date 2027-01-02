"""WEZEN. Exact conditional price limits with a known event-link mechanism."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_zenith as z

MU = 1_000_000
N = 256
COST = Q(1, 128 * N)
SLOTS = {"7": (1, 2), "8": (3, 4)}


def _first(gross):
    return Q(1, 128) // gross + 1 if gross > 0 else None


def _payoff(book, pair):
    u, d = pair
    row = book.raw(Q(u, u + d))
    return u * row[3] + d * row[7]


def _conditional(book, rows):
    total = sum(rows[0])
    baseline = _payoff(book, rows[0])
    gains = {}
    for key, slots in SLOTS.items():
        assert sum(sum(rows[i]) for i in slots) == total
        improved = sum(_payoff(book, rows[i]) for i in slots)
        assert improved >= baseline
        gains[key] = Q(improved - baseline, total * 128 * book.mass)
    return gains


def _entry(gross):
    return {
        "gross_mu": MU * gross,
        "net_mu": MU * (gross - COST),
        "first_n": _first(gross),
    }


def _nonempty(weighted):
    # The best deterministic rule must use at least one word even if all lose.
    return sum(x for x in weighted if x > 0) if max(weighted) > 0 else max(weighted)


def _profile(book, table):
    total = sum(map(sum, table[::5]))
    words = {}
    weighted = []
    fixed = {key: Q(0) for key in (*SLOTS, "best")}
    peaks = {key: Q(0) for key in SLOTS}
    for i in range(0, len(table), 5):
        mass = Q(sum(table[i]), total)
        gains = _conditional(book, table[i : i + 5])
        action = max(gains, key=gains.__getitem__)
        best = gains[action]
        weighted.append(mass * (best - COST))
        for key, value in gains.items():
            fixed[key] += mass * value
            peaks[key] = max(peaks[key], value)
        fixed["best"] += mass * best
        words[f"{i // 5:03b}"] = {
            "prob": mass,
            "best": action,
            **_entry(best),
            **{k: _entry(v) for k, v in gains.items()},
        }
    word = max(words, key=lambda w: words[w]["net_mu"])
    peak = words[word]
    return {
        "words": words,
        "first_n": peak["first_n"],
        "first_by_action": {k: _first(v) for k, v in peaks.items()},
        "max_word": word,
        "max_action": peak["best"],
        "max_net_mu": peak["net_mu"],
        "nonempty_mu": MU * _nonempty(weighted),
        "optional_mu": MU * sum(max(x, 0) for x in weighted),
        "always": {k: _entry(v) for k, v in fixed.items()},
    }


def study():
    tables = a.laws()
    book = z.compile_book()
    return {name: _profile(book, tables[name]["now"]) for name in ("fresh", "original")}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
