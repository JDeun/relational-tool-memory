"""BRIDLE. Public factorial interventions with an independently calibrated probe.

Episode positions in the immutable log identify repeated observations. Only
setting and paired measurements enter inference. All rates are exact for the
factorial design, not uncertainty estimates for finite random samples.
"""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import NamedTuple

type Table = tuple[int, int, int, int]
type Calibration = tuple[tuple[int, int], ...]

BITS = (0, 1)
A = (0, 0, 1, 1)
B = (0, 1, 0, 1)
XOR = (0, 1, 1, 0)
AND = (0, 0, 0, 1)
OR = (0, 1, 1, 1)
ZERO = (0, 0, 0, 0)
KNOWN = (A, B, XOR, AND)
PROBE_ERROR = Fraction(1, 4)


class Event(NamedTuple):
    setting: int
    primary: int
    reference: int


type History = tuple[Event, ...]


def calibrate(inverted: int, failures: int = 1) -> Calibration:
    """Reference device with known stimulus. No command, sign or drift."""
    return tuple(
        (u, u ^ inverted ^ int(k < failures)) for u, k in product(BITS, range(8))
    )


def intervene(
    table: Table, sign: int, drift: int, inverted: int, settings: tuple[int, ...]
) -> History:
    """Only the simulator has the hidden configuration and nuisance indices."""
    return tuple(
        Event(
            j,
            table[j] ^ sign ^ int(i < drift) ^ u,
            u ^ int(k == 0) ^ inverted,
        )
        for j, u, i, k in product(settings, BITS, range(16), range(8))
    )


@dataclass(frozen=True)
class Relation:
    table: Table
    sign: int
    drift: Fraction
    inverted: int
    error: Fraction
    tested: bool

    def predict(self, setting: int) -> int:
        return self.table[setting] ^ self.sign


def infer(events: History, reference: Calibration) -> Relation | None:
    """Infer from observed pairs only. An absent fourth group is provisional."""
    if not reference:
        return None
    mismatch = Fraction(sum(u ^ r for u, r in reference), len(reference))
    if mismatch == Fraction(1, 2):
        return None
    inverted = int(mismatch > Fraction(1, 2))
    q = min(mismatch, 1 - mismatch)
    counts, ones = [0] * 4, [0] * 4
    for j, y, r in events:
        counts[j] += 1
        ones[j] += y ^ r ^ inverted
    tested = bool(counts[3])
    if any(2 * ones[j] == counts[j] for j in range(3 + tested)):
        return None
    majority = [int(2 * k > n) for k, n in zip(ones, counts, strict=True)]
    # Estimate error on the original three groups only. A novel fourth
    # response must not reduce the confidence of the original groups.
    eta = Fraction(
        sum(min(ones[j], counts[j] - ones[j]) for j in range(3)), sum(counts[:3])
    )
    drift = (eta - q) / (1 - 2 * q)
    if not 0 <= drift < Fraction(1, 2):
        return None
    s = majority[0]
    x, y = majority[1] ^ s, majority[2] ^ s
    last = majority[3] ^ s if tested else 1 - x * y
    return Relation((0, x, y, last), s, drift, inverted, q, tested)


def estimate(
    table: Table, sign: int, drift: int, inverted: int
) -> tuple[Table, int, Fraction]:
    """Simulate observations, then return only the fitted quantities."""
    history = intervene(table, sign, drift, inverted, (0, 1, 2, 3))
    relation = infer(history, calibrate(inverted))
    if relation is None:
        raise ValueError("Ambiguous intervention history")
    return relation.table, relation.sign, relation.drift


def _require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def _marginals(events: History) -> int:
    """Count all Cartesian rematches via the product of observed histograms."""
    n = len(events)
    y = sum(e.primary for e in events)
    r = sum(e.reference for e in events)
    _require(2 * y == 2 * r == n, "Unbalanced observation")
    mixed = y * (n - r) + (n - y) * r
    _require(2 * mixed == n * n, "Unpaired observations still predict a direction")
    return n * n


def _snapshot(logs: tuple[History, ...], references: tuple[Calibration, ...]):
    relations = tuple(
        infer(log, ref) for log, ref in zip(logs, references, strict=True)
    )
    predictions = tuple(tuple(r.predict(j) for j in range(4)) for r in relations)
    return relations, predictions


def _replay(base, addition, reference):
    # The other context has its own calibration, observations and relation.
    other = intervene(B, 1, 6, 0, (0, 1, 2, 3))
    refs = reference, calibrate(0)

    def read(log):
        return _snapshot((log, other), refs)

    old = read(base)
    upgraded = base + addition
    new = read(upgraded)
    _require(
        old[0][0].table == XOR and new[0][0].table == OR, "Unchanged false hypothesis"
    )
    _require(
        old[1][0][:3] == new[1][0][:3] and old[1][0][3] != new[1][0][3],
        "Wrong edit scope",
    )
    _require(old[0][1] == new[0][1] and old[1][1] == new[1][1], "Unrelated update")
    withdrawn = upgraded[: len(base)]
    _require(withdrawn == base and read(withdrawn) == old, "Failed withdrawal")
    _require(read(withdrawn + addition) == new, "Failed reapplication")

    # Mask a single event contradicting the original prediction. Its ID
    # is its original offset, even if other observations have equal values.
    prior = old[0][0]
    idx = next(
        i
        for i, e in enumerate(base)
        if (e.primary ^ e.reference ^ prior.inverted) != prior.predict(e.setting)
    )
    saved = base[idx]
    fewer = base[:idx] + base[idx + 1 :]
    smaller = read(fewer)
    _require(
        smaller[0][0].drift < prior.drift and smaller[1] == old[1],
        "Missing single-event response",
    )
    _require(smaller[0][1] == old[0][1], "Unrelated event removal")
    restored = fewer[:idx] + (saved,) + fewer[idx:]
    _require(
        restored == base and read(restored) == old, "Failed single-event restoration"
    )


def _policy(relation, setting, table, sign, drift):
    """Score each policy on the same potential signal, after fixing its request."""
    prediction = relation.predict(setting)
    ask = relation.drift > PROBE_ERROR
    _require(ask == (drift == 6), "Wrong probe request")
    before = after = forced = fixed = lost = 0
    forced_fixed = forced_lost = 0
    for i, k in product(range(16), range(4)):
        d = int(i < drift)
        signal = d ^ int(k == 0)
        updated = prediction ^ (signal if ask else 0)
        always = prediction ^ signal
        target = table[setting] ^ sign ^ d
        hit = prediction == target
        new = updated == target
        before += hit
        after += new
        forced += always == target
        forced_fixed += not hit and always == target
        forced_lost += hit and always != target
        fixed += new and not hit
        lost += hit and not new
    _require(
        after == max(before, forced) == before + fixed - lost, "Ineffective policy"
    )
    _require(
        forced == before + forced_fixed - forced_lost, "Wrong always-probe accounting"
    )
    return Counter(
        rows=64,
        neverRequests=0,
        alwaysRequests=64,
        alwaysFixed=forced_fixed,
        alwaysLost=forced_lost,
        neverHits=before,
        alwaysHits=forced,
        adaptiveHits=after,
        adaptiveRequests=64 * int(ask),
        adaptiveFixed=fixed,
        adaptiveLost=lost,
    )


def report():
    groups = {"known": Counter(), "novel": Counter()}
    by_drift = {1: Counter(), 6: Counter()}
    for table, s, d, e in product((*KNOWN, OR, ZERO), BITS, (1, 6), BITS):
        known = table in KNOWN
        counts = groups["known" if known else "novel"]
        reference = calibrate(e)
        initial = intervene(table, s, d, e, (0, 1, 2))
        prior = infer(initial, reference)
        _require(
            prior is not None and not prior.tested, "Expected provisional relation"
        )
        expected = {OR: XOR, ZERO: AND}.get(table, table)
        _require(prior.table == expected and prior.sign == s, "Wrong first hypothesis")
        extra = intervene(table, s, d, e, (3,))
        events = initial + extra
        final = infer(events, reference)
        _require(
            final == Relation(table, s, Fraction(d, 16), e, Fraction(1, 8), True),
            "Wrong fitted state",
        )
        _require(
            (final.table == prior.table) == known, "Fourth-setting diagnostic failed"
        )
        _require(infer(events, ()) is None, "Missing calibration")
        _require(infer(events, calibrate(e, 4)) is None, "Uninformative calibration")
        counts.update(
            conditions=1,
            provisionalCorrect=int(known),
            provisionalAlias=int(not known),
            finalMatched=1,
            revised=int(not known),
            missingAbstained=1,
            tiedAbstained=1,
            pairedObservations=len(events),
            referencePairs=len(reference),
        )
        for j in range(4):
            group = tuple(event for event in events if event.setting == j)
            counts.update(balancedGroups=1, cartesianPairs=_marginals(group))
            if known:
                by_drift[d].update(_policy(final, j, table, s, d))
        if table == OR:
            _replay(initial, extra, reference)
            counts.update(eventRestorations=1, relationRestorations=1)
    return {
        "history": groups,
        "currentByDrift": {f"{d}/16": row for d, row in by_drift.items()},
        "currentKnownTotal": {k: by_drift[1][k] + by_drift[6][k] for k in by_drift[1]},
        "currentSettingsPerCondition": 4,
        "noiseCombinationsPerSetting": 64,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
