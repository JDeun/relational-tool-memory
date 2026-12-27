"""LACEWING. Learn a switch rate from the likelihoods of selected checks only."""

import json
import random
from typing import NamedTuple

R = 23 / 32
C = 19 / 32
FEE = 1 / 80
GRID = (0.0, 1 / 64, 1 / 8, 1 / 2)
RATES = (*GRID, 1 / 32, 5 / 16)
N = 512
REPS = 32
POLICIES = ("mix", "expanded", "explore", "fixed", "neutral", "slow", "known", "equal")
SEED = 1891100


class View(NamedTuple):
    u: float
    v: float
    a: int
    b: int
    agreement_before: bool


def draw(rng, group, steps=8, rel=R, bias=C):
    def sign(mean):
        return 1 if rng.random() < (1 + mean) / 2 else -1

    theta = sign(group * bias)
    y = 1
    u = v = 1.0
    last = False
    for i in range(steps):
        previous = y
        y = sign(0)
        strong = y * sign(rel)
        weak = sign(0)
        a, b = (strong, weak) if theta == previous else (weak, strong)
        if i + 1 < steps:
            last = a == b
            u = rel * (a if last else a * u)
            v = rel * (a if last else -a * v)
    clone = sign(0)
    probe = theta * (clone * sign(rel) - sign(0)) * clone // 2
    return View(u, v, a, b, last), (0, previous, probe), y


def select(x, p, force=False, rel=R, fee=FEE):
    if x.a == x.b:
        return 0
    if force and x.agreement_before:
        return 2
    plain = abs(p * x.u - (1 - p) * x.v)
    prior = max(plain, abs(2 * p - 1))
    probe = (
        plain / 2
        + sum(
            abs(p * (1 + e * rel) * x.u - (1 - p) * (1 - e * rel) * x.v)
            for e in (-1, 1)
        )
        / 4
    )
    candidates = (rel * plain / 2, rel * prior / 2 - fee, rel * probe / 2 - fee)
    return max(range(3), key=lambda i: round(candidates[i], 12))


def likelihood(x, action, response, rel=R):
    if action == 0:
        return 1.0, 1.0
    if action == 1 and response in (-1, 1):
        return 1 + response * x.u, 1 + response * x.v
    if action == 2 and response in (-1, 0, 1):
        return 1 + response * rel, 1 - response * rel
    raise ValueError("check not observed")


def infer(x, p, action, response, rel=R, bias=C):
    plus, minus = likelihood(x, action, response, rel)
    a = p * plus
    b = (1 - p) * minus
    if x.a == x.b:
        m = x.a * rel
    elif action == 1:
        m = x.a * rel * response * (a - b) / (a + b)
    else:
        m = x.a * rel * (a * x.u - b * x.v) / (a + b)
    evidence = bias * (plus - minus) / (plus + minus)
    return m, evidence


def initial(rates=GRID, expanded=False):
    n = len(rates)
    return [(1 / (2 * n), 1 / (2 * n)) if expanded else (1 / n, 0.0) for _ in rates]


def mean(state, expanded=False):
    return sum(a - b if expanded else b for a, b in state)


def step(state, b, rates=GRID, expanded=False, equal=False):
    if expanded:
        raw = []
        for (pos, neg), h in zip(state, rates, strict=True):
            pos *= 1 + b
            neg *= 1 - b
            raw.append(((1 - h) * pos + h * neg, h * pos + (1 - h) * neg))
        norm = sum(p + n for p, n in raw)
    else:
        raw = [
            (w + b * s, (1 - 2 * h) * (s + b * w))
            for (w, s), h in zip(state, rates, strict=True)
        ]
        norm = sum(w for w, _ in raw)
    if equal:
        if expanded:
            raise ValueError("equal control expects moments")
        return [(1 / len(raw), s / (w * len(raw))) for w, s in raw]
    return [(a / norm, z / norm) for a, z in raw]


def rate_grid(mode, h):
    if mode in ("fixed", "neutral"):
        return ()
    if mode == "known":
        return (h,)
    if mode == "slow":
        return (1 / 64,)
    return GRID


def evaluate(mode, h, tape):
    rates = rate_grid(mode, h)
    expanded = mode == "expanded"
    state = initial(rates, expanded)
    path = []
    for x, replies in tape:
        group = 1 if mode == "fixed" else mean(state, expanded)
        p = (1 + C * group) / 2
        act = select(x, p, mode == "explore")
        response = replies[act]
        m, b = infer(x, p, act, response)
        if rates:
            state = step(state, b, rates, expanded, mode == "equal")
        path.append((act, m, group, b))
    weights = [pos + neg if expanded else pos for pos, neg in state]
    return path, weights


def stream(seed, h, n=N):
    rng = random.Random(seed)
    group = rng.choice((-1, 1))
    tape = []
    for _ in range(n):
        tape.append(draw(rng, group))
        if rng.random() < h:
            group = -group
    views = [(x, answers) for x, answers, _ in tape]
    runs = {k: evaluate(k, h if k == "known" else None, views) for k in POLICIES}
    truth = [row[2] for row in tape]
    base = runs["mix"][0]
    out = {}
    for k, (path, weights) in runs.items():
        win = loss = hits = prior = clone = decisions = disagree = info = 0
        error = brier = 0.0
        for row, ref, y in zip(path, base, truth, strict=True):
            act, m, mu, e = row
            ok = (m >= -1e-11) == (y > 0)
            other = (ref[1] >= -1e-11) == (y > 0)
            hits += ok
            win += other and not ok
            loss += ok and not other
            prior += act == 1
            clone += act == 2
            info += abs(e) > 1e-12
            decisions += act != ref[0]
            disagree += ok != other
            error = max(error, abs(mu - ref[2]), abs(m - ref[1]))
            brier += (m - y) ** 2 / 4
        out[k] = {
            "hits": hits,
            "prior": prior,
            "clone": clone,
            "info": info,
            "fixed": win,
            "lost": loss,
            "decision_diff": decisions,
            "answer_diff": disagree,
            "max_error": error,
            "brier": brier / n,
            "weights": weights,
            "net": (hits - FEE * (prior + clone)) / n,
        }
    return out


def summarize(rows):
    out = {}
    for k in POLICIES:
        parts = [r[k] for r in rows]
        units = [80 * r["hits"] - r["prior"] - r["clone"] for r in parts]
        gaps = [
            80 * (r["mix"]["hits"] - r[k]["hits"])
            - r["mix"]["prior"]
            - r["mix"]["clone"]
            + r[k]["prior"]
            + r[k]["clone"]
            for r in rows
        ]
        out[k] = {
            j: sum(r[j] for r in parts)
            for j in (
                "hits",
                "prior",
                "clone",
                "info",
                "fixed",
                "lost",
                "decision_diff",
                "answer_diff",
            )
        }
        out[k].update(
            weights=[
                sum(v) / len(rows)
                for v in zip(*(r["weights"] for r in parts), strict=True)
            ],
            net=sum(units) / (80 * len(rows) * N),
            brier=sum(v["brier"] for v in parts) / len(rows),
            max_error=max(r["max_error"] for r in parts),
            wins=sum(g > 0 for g in gaps),
            losses=sum(g < 0 for g in gaps),
            ties=gaps.count(0),
            gain=sum(gaps) / 80,
            min_leave=(sum(gaps) - max(gaps)) / 80,
        )
    return out


def study():
    cases = {}
    allrows = []
    for i, h in enumerate(RATES):
        start = SEED + 100 * i
        rows = [stream(start + j, h) for j in range(REPS)]
        cases[str(h)] = {"seed": start, "summary": summarize(rows), "streams": rows}
        allrows.extend(rows)
    return {"grid": GRID, "cases": cases, "summary": summarize(allrows)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
