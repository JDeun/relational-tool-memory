"""BELLMINER. Screen ordinary pairs before paying for training information.

Ordinary report signs give no environment information. Their agreement
still determines the information available from a perfect copy check.
Forcing two events uses a separate fresh tool, consumes the same single
opportunity, and cannot be combined with the copy check. Test questions
never update the training posterior. Only future utility is optimized.
"""

import json
from fractions import Fraction as F
from functools import cache
from typing import NamedTuple

import rtm_repair_memodaydory_wrybill as w

HORIZONS = (1, 2, 4, 8, 16, 64, 256)
LIMIT = 4
ACTIONS = ("stop", "skip", "audit", "force")


class Result(NamedTuple):
    hits: F
    paid: F
    identification: F
    audits: F
    forces: F
    skipped: F
    unused: F

    @property
    def cost(self):
        return w.COST * (self.audits + 2 * self.forces)

    def net(self, horizon):
        return self.hits - w.COST * self.paid - self.cost / horizon

    def spend(self, action):
        if action not in ACTIONS[1:]:
            raise ValueError("expected one action consuming an opportunity")
        return self._replace(
            audits=self.audits + int(action == "audit"),
            forces=self.forces + int(action == "force"),
            skipped=self.skipped + int(action == "skip"),
        )

    def report(self, horizon):
        return {
            **self._asdict(),
            "trainingCost": self.cost,
            "testNet": self.hits - w.COST * self.paid,
            "net": self.net(horizon),
        }


def average(rows):
    if sum(p for p, _ in rows) != 1:
        raise ArithmeticError("branch probabilities do not sum to one")
    return Result(
        *(sum(p * result[j] for p, result in rows) for j in range(len(Result._fields)))
    )


@cache
def finish(h, remaining):
    """MAP ties favor H. Test decisions use the full mixture, not MAP."""
    high, low = w.followup("H", h), w.followup("L", h)

    def expected(k):
        return h * high[k] + (1 - h) * low[k]

    return Result(
        expected("hit"),
        expected("buy"),
        h if h >= w.HALF else 1 - h,
        F(),
        F(),
        F(),
        F(remaining),
    )


@cache
def channels():
    high, low = (w.groups(env, "ordinary") for env in ("H", "L"))
    if high != low or high[2]:
        raise ArithmeticError("free selection would change the prior")
    agree, disagree, _ = high
    audit = tuple(w.groups(env, "audit") for env in ("H", "L"))
    if any(x + z != agree or y != disagree for x, y, z in audit):
        raise ArithmeticError("copy likelihood incompatible with ordinary pair")
    # The two possible outcomes are noncopy/copy for audit and
    # disagreement/agreement for a separate, forced sample.
    return agree, {
        "agree": tuple(t[2] / agree for t in audit),
        "disagree": (F(), F()),
        "force": tuple(w.groups(env, "force")[0] for env in ("H", "L")),
    }


def updates(h, channel):
    """Mass and posterior H for each possible observation."""
    a, b = channels()[1][channel]
    out = []
    for x, y in ((1 - a, 1 - b), (a, b)):
        mass = h * x + (1 - h) * y
        if mass:
            out.append((mass, h * x / mass))
    return out


@cache
def fixed(method, count, limit):
    if method not in ("audit", "force") or not 0 <= count <= limit:
        raise ValueError("invalid fixed action count")
    rows = []
    for a, b in w.likelihoods(method, count):
        value = finish(a / (a + b), limit - count)
        rows.append(((a + b) / 2, value))
    return average(rows)._replace(
        audits=F(count if method == "audit" else 0),
        forces=F(count if method == "force" else 0),
    )


def optimize(horizon, limit=LIMIT, audit_only=False):
    """Decide separately after each free observation. Earlier actions are sunk."""
    agree, _ = channels()

    @cache
    def visit(h, remaining):
        stop = finish(h, remaining)
        if not remaining:
            return {"agree": "stop", "disagree": "stop"}, stop
        skip = visit(h, remaining - 1)[1].spend("skip")

        def buy(channel, act):
            rows = [
                (p, visit(post, remaining - 1)[1]) for p, post in updates(h, channel)
            ]
            return average(rows).spend(act)

        force = None if audit_only else buy("force", "force")
        first = {}
        branches = []
        for kind, weight in (("agree", agree), ("disagree", 1 - agree)):
            options = [stop, skip, buy(kind, "audit")]
            if force is not None:
                options.append(force)
            # max retains the first action on equal exact utility.
            best = max(range(len(options)), key=lambda i: options[i].net(horizon))
            if kind == "disagree" and ACTIONS[best] == "audit":
                raise ArithmeticError("paid for a known noncopy")
            first[kind] = ACTIONS[best]
            branches.append((weight, options[best]))
        result = average(branches)
        if result.audits + result.forces + result.skipped + result.unused != remaining:
            raise ArithmeticError("incorrect opportunity budget")
        return first, result

    result = visit(w.HALF, limit)
    visit.cache_clear()
    return result


def compare(horizon, limit=LIMIT):
    first, adapt = optimize(horizon, limit)
    restricted, only = optimize(horizon, limit, True)
    controls = {}
    for method in ("audit", "force"):
        options = [fixed(method, k, limit) for k in range(limit + 1)]
        controls[method] = max(options, key=lambda x: x.net(horizon))
    best = max(controls, key=lambda k: controls[k].net(horizon))
    baseline = finish(w.HALF, limit)
    if (
        adapt.net(horizon) < max(controls[best].net(horizon), only.net(horizon))
        or only.net(horizon) < controls["audit"].net(horizon)
        or controls[best].net(horizon) < baseline.net(horizon)
    ):
        raise ArithmeticError("a feasible control exceeded the optimum")
    return {
        "adaptive": {"first": first, **adapt.report(horizon)},
        "auditOnly": {"first": restricted, **only.report(horizon)},
        "fixed": {name: v.report(horizon) for name, v in controls.items()},
        "bestFixed": best if controls[best].cost else "none",
        "none": baseline.report(horizon),
        "gainVsFixed": adapt.net(horizon) - controls[best].net(horizon),
        "gainVsAuditOnly": adapt.net(horizon) - only.net(horizon),
        "gainVsNone": adapt.net(horizon) - baseline.net(horizon),
    }


def study():
    rows = {str(q): compare(q) for q in HORIZONS}
    return {
        "summary": {
            k: {
                **row["adaptive"],
                "bestFixed": row["bestFixed"],
                "gainVsFixed": row["gainVsFixed"],
                "gainVsAuditOnly": row["gainVsAuditOnly"],
                "gainVsNone": row["gainVsNone"],
            }
            for k, row in rows.items()
        },
        "horizons": rows,
        "agreement": channels()[0],
        "observationGivenHL": channels()[1],
        "opportunities": LIMIT,
        "cost": w.COST,
        "note": (
            "Conditional rates in H,L order refer to a copy for agree/disagree and agreement for force. "
            "Hits and paid are per test question. Identification is expected environment MAP accuracy. "
            "Net includes training cost divided by horizon and test probe fees. Skipped consumes one "
            "free opportunity. Unused counts all opportunities left at stop. Tied fixed policies prefer "
            "fewer samples within a method and then audit over force across methods."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
