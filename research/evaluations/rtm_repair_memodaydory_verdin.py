"""VERDIN. Exact utility of one fresh inspection after repeated reports.

One latent reliability per tool. Event signs are independent conditional on it.
Each counterfactual uses the same source and potential report, including when
one arm skips the inspection. The latent truth never follows a ledger edit.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod

RELIABILITY = tuple(F(i, 4) for i in (-3, -1, 1, 3))
PRIORS = tuple(F(i, 16) for i in range(1, 16))
COST = F(1, 64)


@cache
def law(n, k):
    """Probability of an ordered history and its posterior first two moments."""
    if not 0 <= k <= n:
        raise ValueError("Invalid hit count")
    prob = [((1 + t) / 2) ** k * ((1 - t) / 2) ** (n - k) / 4 for t in RELIABILITY]
    mass = sum(prob)

    def moment(j):
        return sum(w * t**j for w, t in zip(prob, RELIABILITY, strict=True)) / mass

    return mass, moment(1), moment(2)


def joint(q, t):
    """Rows are latent sources A/B, columns are potential reports A/B."""
    a = (1 + t) / 2
    return (((1 - q) * a, (1 - q) * (1 - a)), (q * (1 - a), q * a))


@cache
def predict(q, t):
    a, b = joint(q, t)
    gain = sum(max(i, j) for i, j in zip(a, b, strict=True)) - max(q, 1 - q)
    if gain <= COST:
        return False, (int(q > F(1, 2)),) * 2
    return True, tuple(int(j > i) for i, j in zip(a, b, strict=True))


@cache
def rules(n, k):
    return tuple(predict(q, law(n, k)[1]) for q in PRIORS)


@cache
def rebuild(signs):
    """Oracle from the raw events; the powers of eight cancel in the mean."""
    weights = [(j, prod(4 + j * s for s in signs)) for j in (-3, -1, 1, 3)]
    t = F(sum(j * w for j, w in weights), 4 * sum(w for _, w in weights))
    # Symmetric binary channel: a paid answer follows (or reverses)
    # the reply only if it beats the prior by strictly more than the cost.
    plan = tuple(
        (True, (int(t < 0), int(t > 0)))
        if abs(t) > abs(2 * q - 1) + 2 * COST
        else (False, (int(2 * q > 1),) * 2)
        for q in PRIORS
    )
    return t, plan


class Ledger:
    """Local report IDs and event IDs are independent within each tool."""

    def __init__(self):
        self.reports = {}
        self.links = {}
        self.counts = {}

    def update(self, tool, sign, events, reports):
        n, k, r, h = self.counts.get(tool, (0, 0, 0, 0))
        hit = int(sign == 1)
        self.counts[tool] = (
            n + events,
            k + events * hit,
            r + reports,
            h + reports * hit,
        )

    def add(self, tool, report, event, sign):
        if sign not in (-1, 1) or (tool, report) in self.reports:
            raise ValueError("Invalid or repeated report ID")
        ids = self.links.setdefault((tool, event), set())
        if ids and self.reports[tool, next(iter(ids))][1] != sign:
            raise ValueError("Inconsistent event requires revision")
        self.update(tool, sign, int(not ids), 1)
        self.reports[tool, report] = (event, sign)
        ids.add(report)

    def retract(self, tool, report):
        event, sign = self.reports.pop((tool, report))
        ids = self.links[tool, event]
        ids.remove(report)
        self.update(tool, sign, -int(not ids), -1)
        if not ids:
            del self.links[tool, event]

    def revise(self, tool, event, sign):
        if sign not in (-1, 1):
            raise ValueError("Bad sign")
        ids = self.links[tool, event]
        old = self.reports[tool, next(iter(ids))][1]
        self.update(tool, old, -1, -len(ids))
        for report in ids:
            self.reports[tool, report] = (event, sign)
        self.update(tool, sign, 1, len(ids))

    def delete(self, tool, event):
        for report in sorted(self.links[tool, event]):
            self.retract(tool, report)


def audit(signs, copies):
    """Rebuild both tools independently after each operation."""
    ledger = Ledger()
    for tool, history, repeats in ((0, signs, copies), (1, (1, -1), 2)):
        for i, sign in enumerate(history):
            for j in range(repeats if i == 0 else 1):
                ledger.add(tool, (i, j), i, sign)

    def verify(first, r):
        expected = {}
        for tool, history, repeats in ((0, (first, *signs[1:]), r), (1, (1, -1), 2)):
            events = history if repeats else history[1:]
            reports = (history[0],) * repeats + history[1:]
            n, k, h, w = ledger.counts[tool]
            if (n, k, h, w) != (
                len(events),
                events.count(1),
                len(reports),
                reports.count(1),
            ):
                raise ArithmeticError("Event or report totals changed")
            for size, hits, history_signs in ((n, k, events), (h, w, reports)):
                if (law(size, hits)[1], rules(size, hits)) != rebuild(history_signs):
                    raise ArithmeticError("Reader mismatch")
            for i, sign in enumerate(history):
                for j in range(repeats if i == 0 else 1):
                    expected[tool, (i, j)] = (i, sign)
        links = {}
        for (tool, report), (event, _) in expected.items():
            links.setdefault((tool, event), set()).add(report)
        if ledger.reports != expected or ledger.links != links:
            raise ArithmeticError("Report isolation failed")
        return ledger.counts[0]

    first = signs[0]
    original = verify(first, copies)
    ledger.retract(0, (0, copies - 1))
    verify(first, copies - 1)
    ledger.add(0, (0, copies - 1), 0, first)
    verify(first, copies)
    ledger.revise(0, 0, -first)
    wrong = verify(-first, copies)
    ledger.revise(0, 0, first)
    verify(first, copies)
    ledger.revise(0, 0, -first)
    verify(-first, copies)
    ledger.delete(0, 0)
    verify(-first, 0)
    for j in range(copies):
        ledger.add(0, (0, j), 0, -first)
    verify(-first, copies)
    ledger.revise(0, 0, first)
    verify(first, copies)
    return original, wrong


@cache
def conditional(original, wrong):
    """Expected scores conditional on the actual independent event sequence."""
    mass, t, second = law(*original[:2])
    u = law(*original[2:])[1]
    plans = [rules(*c[i : i + 2]) for c in (original, wrong) for i in (0, 2)]
    out = {
        k: F()
        for k in (
            "eventsMSE",
            "reportsMSE",
            "mseIncrease",
            "inspectionDiff",
            "answerDiff",
        )
    }
    out["eventsMSE"] = second - t * t
    out["reportsMSE"] = second - 2 * t * u + u * u
    out["mseIncrease"] = (t - u) ** 2
    tags = ("events", "reports", "wrongEvents", "wrongReports")
    for name in tags:
        out[name + "Hit"] = out[name + "Buy"] = F()
    for name in tags[:2]:
        out[name + "CorrectionFixed"] = out[name + "CorrectionLost"] = F()
    for pos, q in enumerate(PRIORS):
        arms = [p[pos] for p in plans]
        for name, (buy, _) in zip(tags, arms, strict=True):
            out[name + "Buy"] += int(buy)
        out["inspectionDiff"] += int(arms[0][0] != arms[1][0])
        # Always score using t conditional on the true events.
        for source, row in enumerate(joint(q, t)):
            for reply, weight in enumerate(row):
                hits = [ans[reply] == source for _, ans in arms]
                out["answerDiff"] += weight * (hits[0] != hits[1])
                for name, hit in zip(tags, hits, strict=True):
                    out[name + "Hit"] += weight * hit
                for j, name in enumerate(tags[:2]):
                    out[name + "CorrectionFixed"] += weight * (
                        hits[j] and not hits[j + 2]
                    )
                    out[name + "CorrectionLost"] += weight * (
                        not hits[j] and hits[j + 2]
                    )
    for key in out:
        if not key.endswith(("MSE", "Increase")):
            out[key] /= len(PRIORS)
    for name in tags:
        out[name + "Net"] = out[name + "Hit"] - COST * out[name + "Buy"]
    out["duplicateRegret"] = out["eventsNet"] - out["reportsNet"]
    if (
        out["duplicateRegret"] < 0
        or out["reportsMSE"] - out["eventsMSE"] != out["mseIncrease"]
    ):
        raise ArithmeticError("Bayes consistency failed")
    return mass, out


def evaluate(n, copies):
    totals = {}
    prob = F()
    opposite = F()
    example = None
    for signs in product((-1, 1), repeat=n):
        original, wrong = audit(signs, copies)
        weight, values = conditional(original, wrong)
        prob += weight
        for k, v in values.items():
            totals[k] = totals.get(k, F()) + weight * v
        t = law(*original[:2])[1]
        u = law(*original[2:])[1]
        if t * u < 0 and abs(u) > abs(t):
            opposite += weight
            if example is None:
                q = F(1, 2)
                example = {
                    "signs": signs,
                    "reportsOfFirst": copies,
                    "eventsT": t,
                    "reportsT": u,
                    "priorB": q,
                    "eventsAction": predict(q, t),
                    "reportsAction": predict(q, u),
                }
    if prob != 1:
        raise ArithmeticError("Invalid sequence law")
    for name in ("events", "reports"):
        fixed = totals[name + "CorrectionFixed"]
        lost = totals[name + "CorrectionLost"]
        wrong = "wrong" + name.title()
        if totals[name + "Hit"] - totals[wrong + "Hit"] != fixed - lost:
            raise ArithmeticError("Unmatched corrections")
        totals[name + "CorrectionHitChange"] = fixed - lost
        totals[name + "CorrectionNetChange"] = (
            totals[name + "Net"] - totals[wrong + "Net"]
        )
        totals[name + "FalseEditFixed"] = lost
        totals[name + "FalseEditLost"] = fixed
    return {
        "events": n,
        "copies": copies,
        "histories": 2**n,
        "scores": totals,
        "oppositeOverconfidence": opposite,
        "example": example,
    }


def study():
    rows = [evaluate(n, c) for n in (2, 4, 8) for c in (1, 2, 4, 8)]
    equal = all(
        not any(
            r["scores"][k]
            for k in ("inspectionDiff", "answerDiff", "mseIncrease", "duplicateRegret")
        )
        for r in rows
        if r["copies"] == 1
    )
    summary = {
        "singleReportEqual": equal,
        "auditedHistories": sum(r["histories"] for r in rows),
        "auditPass": True,
        "checkedOperations": [
            "initial",
            "retractReport",
            "restoreReport",
            "reviseEvent",
            "undoRevision",
            "reapplyRevision",
            "deleteEvent",
            "restoreEvent",
            "restoreTruth",
        ],
        "oppositeExample": next((r["example"] for r in rows if r["example"]), None),
        "maxRegret": max(r["scores"]["duplicateRegret"] for r in rows),
        "maxMSEIncrease": max(r["scores"]["mseIncrease"] for r in rows),
        "maxAnswerDiff": max(r["scores"]["answerDiff"] for r in rows),
        "maxInspectionDiff": max(r["scores"]["inspectionDiff"] for r in rows),
    }
    return {
        "rows": rows,
        "summary": summary,
        "note": (
            "Exact fractions under the true event law and uniform B priors. Each example action is [buy, answers for A and B replies]. "
            "Wrong means a misrecorded first event, with all linked reports changed. Correction reverses that edit. "
            "Paired answers use identical sources and potential replies, with each policy choosing whether to buy. "
            "The same independent histories recur across report multiplicities. Audit checks reference counts, reports and unrelated tool after every edit."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
