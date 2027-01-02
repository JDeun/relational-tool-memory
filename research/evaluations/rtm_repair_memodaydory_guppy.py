"""GUPPY. Repair ordered diagnostics before three adaptive, independently paid checks."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

SIGNS = (-1, 1)
PRICES = (Q(1, 32), Q(1, 8), Q(1, 4))
START = Q(3, 4)
OLD = Q(7, 8)
FRESH = Q(15, 16)
DEFER = Q(3, 4)
FIXED = tuple(product((0, 1), repeat=3))


def label(signs):
    return "".join("+" if z == 1 else "-" for z in signs)


def flip_first(signs):
    return (-signs[0], *signs[1:])


def predict(p):
    return (1 + 6 * p) / 8


def read(p, z, accuracy):
    if z not in SIGNS:
        raise ValueError("invalid diagnostic")
    chance = accuracy if z == 1 else 1 - accuracy
    mass = p * chance + (1 - p) * (1 - chance)
    return mass, p * chance / mass


def posterior(signs):
    """The last recorded diagnostic and first optional check both concern H2."""
    if len(signs) != 3:
        raise ValueError("three original records required")
    p = START
    prob = Q(1)
    for i, z in enumerate(signs):
        likelihood, p = read(p if i == 0 else predict(p), z, OLD)
        prob *= likelihood
    return prob, p


def multiply(l, r):
    a, b, c, d = l
    e, f, g, h = r
    return a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h


def advance(z):
    # Transition then observation with the common 1/64 factor suppressed.
    pos, neg = (7, 1) if z == 1 else (1, 7)
    return 7 * pos, pos, neg, 7 * neg


def repair_tail(signs):
    return multiply(advance(signs[2]), advance(signs[1]))


def revise(tail, first):
    # Keep the previously recorded suffix. No regenerated measurements.
    u, v = (21, 1) if first == 1 else (3, 7)
    a, b, c, d = tail
    pos, neg = a * u + b * v, c * u + d * v
    return Q(pos + neg, 32 * 64**2), Q(pos, pos + neg)


def direction(p):
    if max(p, 1 - p) <= DEFER:
        return 0
    return 1 if p > 1 - p else -1


class Value(NamedTuple):
    hits: Q
    abstain: Q
    calls: Q

    def net(self, price):
        return self.hits + DEFER * self.abstain - price * self.calls


EMPTY = Value(Q(), Q(), Q())


class Plan(NamedTuple):
    value: Value
    tree: tuple


@cache
def option(p, n, price, rule, check):
    hits = abstain = Q()
    calls = Q(check)
    tree = []
    for z in SIGNS if check else (0,):
        prob, current = read(p, z, FRESH) if check else (Q(1), p)
        sign = direction(current)
        tail = solve(
            predict(current),
            n - 1,
            price,
            rule[1:] if isinstance(rule, tuple) else rule,
        )
        hits += prob * (tail.value.hits + (max(current, 1 - current) if sign else 0))
        abstain += prob * (tail.value.abstain + int(sign == 0))
        calls += prob * tail.value.calls
        tree.append((z, sign, tail.tree))
    return Plan(Value(hits, abstain, calls), (int(check), tuple(tree)))


@cache
def solve(p, n, price, rule="adaptive"):
    if n == 0:
        return Plan(EMPTY, ())
    if n < 0:
        raise ValueError("negative horizon")
    if isinstance(rule, tuple):
        if len(rule) != n:
            raise ValueError("invalid scheduled length")
        return option(p, n, price, rule, rule[0])
    if rule not in ("adaptive", "myopic"):
        raise ValueError("invalid policy")
    look = n if rule == "adaptive" else 1
    # On ties stop buying for this time only. A later check is still allowed.
    vals = [option(p, look, price, "adaptive", act).value.net(price) for act in (0, 1)]
    return option(p, n, price, rule, int(vals[1] > vals[0]))


def latent(signs):
    """Independent joint enumeration, with the old diagnostic at indices 0,1,2."""
    weights = defaultdict(Q)
    for path in product(SIGNS, repeat=5):
        v = Q(3 if path[0] == 1 else 1, 4)
        for i in range(4):
            v *= Q(7 if path[i] == path[i + 1] else 1, 8)
        for i, z in enumerate(signs):
            v *= Q(7 if path[i] == z else 1, 8)
        weights[path[2:]] += v
    mass = sum(weights.values())
    return mass, tuple((seq, w / mass) for seq, w in weights.items())


def partition(weights, z):
    reduced = defaultdict(Q)
    pos = neg = Q()
    for path, w in weights:
        if z:
            w *= Q(15 if path[0] == z else 1, 16)
        if path[0] > 0:
            pos += w
        else:
            neg += w
        reduced[path[1:]] += w
    return pos, neg, tuple(reduced.items())


@cache
def expand(weights, n, price, rule):
    """Compute both decision values by partitioning paths on purchased signs only."""
    if not n:
        return EMPTY, ()
    total = sum(w for _, w in weights)
    values = []
    immediate = []
    for ask in (0, 1):
        hits = defer = Q()
        calls = ask * total
        now = -price * calls
        for z in SIGNS if ask else (0,):
            a, b, remaining = partition(weights, z)
            stop = (a + b) * Q(3, 4)
            now += max(a, b, stop)
            future = expand(
                remaining, n - 1, price, rule[1:] if isinstance(rule, tuple) else rule
            )[0]
            hits += future.hits + (max(a, b) if max(a, b) > stop else 0)
            defer += future.abstain + (a + b if max(a, b) <= stop else 0)
            calls += future.calls
        values.append(Value(hits, defer, calls))
        immediate.append(now)
    if isinstance(rule, tuple):
        action = rule[0]
    elif rule == "myopic":
        action = int(immediate[1] > immediate[0])
    else:
        action = int(values[1].net(price) > values[0].net(price))
    return values[action], tuple(v.net(price) for v in values)


def actual(weights, tree, price):
    """Evaluate a stored rule under corrected hidden paths, not its own prior."""
    if not tree:
        return Q()
    ask, children = tree
    value = -price * ask * sum(w for _, w in weights)
    for z, guess, subtree in children:
        a, b, remaining = partition(weights, z)
        value += a if guess == 1 else b if guess == -1 else DEFER * (a + b)
        value += actual(remaining, subtree, price)
    return value


def first(tree):
    check, rows = tree
    return {"check": check, "direction": [v for _, v, _ in rows]}


def display(plan, c):
    v = plan.value
    return {
        **first(plan.tree),
        "hits": v.hits,
        "defer": v.abstain,
        "calls": v.calls,
        "spend": v.calls * c,
        "net": v.net(c),
    }


def evaluate(p, paths, c):
    details = {}
    net = {}
    for rule in ("adaptive", "myopic", *FIXED):
        plan = solve(p, 3, c, rule)
        independent, forced = expand(paths, 3, c, rule)
        if plan.value != independent:
            raise ArithmeticError("path value mismatch")
        if isinstance(rule, tuple):
            net["".join(map(str, rule))] = independent.net(c)
        else:
            details[rule] = display(plan, c)
            if rule == "adaptive":
                advantages = []
                for n in range(1, 4):
                    v, q = expand(paths, n, c, rule)
                    gap = option(p, n, c, rule, 1).value.net(c) - option(
                        p, n, c, rule, 0
                    ).value.net(c)
                    if v != solve(p, n, c).value or gap != q[1] - q[0]:
                        raise ArithmeticError("check advantage mismatch")
                    advantages.append(gap)
                details["first_gaps"] = advantages
                details["first_values"] = forced
    details["schedules"] = net
    details["best_fixed"] = max(net.values())
    details["best_schedules"] = [k for k, v in net.items() if v == max(net.values())]
    return details


def versions(log, c, joints):
    tail = repair_tail(log)
    states = []
    for signs in (log, flip_first(log), log, flip_first(log)):
        reduced = revise(tail, signs[0])
        if reduced != posterior(signs):
            raise ArithmeticError("suffix repair")
        plan = solve(reduced[1], 3, c)
        if plan != solve(posterior(signs)[1], 3, c):
            raise ArithmeticError("policy repair")
        states.append((reduced, plan))
    if states[:2] != states[2:]:
        raise ArithmeticError("undo/redo")
    old, new = states[0][1], states[1][1]
    real = joints[flip_first(log)]
    return {
        "before": first(old.tree),
        "after": first(new.tree),
        "check_changed": old.tree[0] != new.tree[0],
        "direction_changed_same_check": old.tree[0] == new.tree[0]
        and first(old.tree) != first(new.tree),
        "policy_changed": old.tree != new.tree,
        "old_policy_actual": actual(real, old.tree, c),
        "corrected_actual": actual(real, new.tree, c),
    }


def group_cases(records, price, mode):
    # For an archived sum the first sign may no longer be available for repair.
    groups = defaultdict(list)
    for log, (w, p, _) in records.items():
        groups[sum(flip_first(log) if mode == "corrected" else log)].append((log, w, p))
    total = Q()
    out = {}
    for key, items in groups.items():
        mass = sum(w for _, w, _ in items)
        mean = sum(w * p for _, w, p in items) / mass
        chosen = solve(mean, 3, price)
        full = sum(w * solve(p, 3, price).value.net(price) for _, w, p in items)
        grouped = mass * chosen.value.net(price)
        replay = sum(
            w * actual(records[log][2], chosen.tree, price) for log, w, _ in items
        )
        if grouped != replay or grouped > full:
            raise ArithmeticError("coarsening")
        plans = [solve(p, 3, price).tree for _, _, p in items]
        out[key] = {
            "mass": mass,
            "posterior": mean,
            "first": first(chosen.tree),
            "full_policies": len(set(plans)),
            "full_checks": sorted({v[0] for v in plans}),
            "records": [label(log) for log, _, _ in items],
            "loss": full - grouped,
        }
        total += grouped
    return {"net": total, "groups": out}


def study():
    logs = list(product(SIGNS, repeat=3))
    joints = {}
    records = {}
    for signs in logs:
        w, paths = latent(signs)
        rate, p = posterior(signs)
        if rate != w or sum(v for path, v in paths if path[0] > 0) != p:
            raise ArithmeticError("joint mismatch")
        joints[signs] = paths
        records[flip_first(signs)] = (w, p, paths)
    if sum(v[0] for v in records.values()) != 1:
        raise ArithmeticError("total mass")
    summary = {}
    for c in PRICES:
        rows = {}
        for log, (w, p, paths) in records.items():
            row = evaluate(p, paths, c)
            edits = versions(log, c, joints)
            if edits["corrected_actual"] != row["adaptive"]["net"]:
                raise ArithmeticError("corrected utility")
            rows[label(log)] = {
                "corrected": label(flip_first(log)),
                "mass": w,
                "prior": posterior(log)[1],
                "posterior": p,
                "edits": edits,
                **row,
            }
        aggregate = {
            key: sum(v["mass"] * v[key]["net"] for v in rows.values())
            for key in ("adaptive", "myopic")
        }
        aggregate["fixed_after_history"] = sum(
            v["mass"] * v["best_fixed"] for v in rows.values()
        )
        aggregate["fixed_before_history"] = max(
            sum(v["mass"] * v["schedules"][k] for v in rows.values())
            for k in rows["+++"]["schedules"]
        )
        aggregate["uncorrected_actual"] = sum(
            v["mass"] * v["edits"]["old_policy_actual"] for v in rows.values()
        )
        compressed = {k: group_cases(records, c, k) for k in ("corrected", "delivered")}
        summary[str(c)] = {"records": rows, "net": aggregate, "sum_only": compressed}
    return {
        "prices": summary,
        "log_keys": "delivered",
        "tie": "skip or abstain",
        "responses_if_checked": [-1, 1],
        "old_paid": 3,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
        )
    )
