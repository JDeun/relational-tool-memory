"""R1219. Enumerate possible adaptive check schedules after a single trust update."""

import math

import numpy as np
import rtm_trust_aligned_score as baseline
import torch

plan, b, root, digest = baseline.plan, baseline.b, baseline.root, baseline.digest
test = baseline.trial.test
PATH = root / "rtm-autoresearch-1219-curves.json.gz"
DIRECT = "05e891af7d119ba2c8bed2b0a6ca3bfb5ec17ee02cfc4597086e015f1e155949"
CUT = 32
WIDTH = 1e-9


def coefficients(joint, price):
    # [before/after, state, reply, y]. Columns below are constant and slope in z=exp(16s).
    p = joint.sum((1, 3)).T
    a = joint[:, 1:3].sum((1, 3)).T
    assert p.shape == a.shape == (2, 2) and price >= 0 and np.all(p > 0)
    u = np.convolve(a[1], p[0])
    v = np.convolve(a[0], p[1])
    mass = p.sum(0)
    cost = price * np.convolve(np.convolve(p[0], p[1]), np.convolve(mass, mass))
    return np.convolve(u - v, u - v) - cost, np.convolve(u + v, u + v) + cost


# Coefficients of (lo*u+hi*v)^k (u+v)^(4-k), in u^(4-j)v^j.
BASIS = np.array(
    [
        [
            [
                math.comb(k, i) * math.comb(4 - k, j - i)
                if i <= k and 0 <= j - i <= 4 - k
                else 0
                for i in range(5)
            ]
            for k in range(5)
        ]
        for j in range(5)
    ]
)
POW = np.arange(5)


def split(joint, price, ranges):
    if price <= 0:
        return {True: ranges}
    poly, scale = coefficients(joint, price)
    stack = list(ranges)
    branches = {True: [], False: []}
    while stack:
        lo, hi = stack.pop()
        # z=exp(lo)*(u+exp(hi-lo)*v)/(u+v). All basis monomials are nonnegative.
        weights = (BASIS @ np.exp((hi - lo) * POW)) * np.exp(lo * POW)
        bound = weights @ poly
        tol = 1e-12 * (weights @ scale)
        if np.all(bound > tol):
            verdict = (True,)
        elif np.all(bound < -tol):
            verdict = (False,)
        elif hi - lo < WIDTH or np.all(abs(bound) <= tol):
            verdict = (True, False)
        else:
            mid = (lo + hi) / 2
            stack.extend([(mid, hi), (lo, mid)])
            continue
        for flag in verdict:
            branches[flag].append((lo, hi))

    def merge(items):
        result = []
        for lo, hi in sorted(items):
            if result and result[-1][1] == lo:
                result[-1] = (result[-1][0], hi)
            else:
                result.append((lo, hi))
        return result

    return {k: merge(v) for k, v in branches.items() if v}


def templates(rows, error, prior):
    temp = np.zeros((64, len(prior)))
    output = []
    for row in rows:
        obs, base, same = plan.policy.age.decode(row, None, error)
        choices = {None: (base, same)}
        if row[3] is not None:
            for bit in (0, 1):
                _, base, same = plan.policy.age.decode(row, bit, error)
                choices[bit] = (base, same)
        pred = temp @ obs
        evidence = pred.sum(1)
        output.append((obs, pred, evidence, choices))
        temp *= obs.sum(1)
        np.divide(temp, evidence[:, None], out=temp, where=evidence[:, None] > 0)
        temp[1:] = temp[:-1].copy()
        temp[0] = prior
    return output


def expand(args, h, cost, schedule, archive):
    first, prior, rows, error = args
    n, k = len(rows), len(first)
    fixed = templates(rows, error, prior)
    before = np.zeros((2, k))
    before[0] = first
    empty = np.zeros((2, n, k))
    nodes = [(before, before * 0, empty, empty, {}, [(-16.0, 16.0)], [])]
    j = 0
    for t, (obs, pred, evidence, choices) in enumerate(fixed):
        new = []
        exit_rate = h[1, :, None]
        for before, recovered, change, fault, used, ranges, curve in nodes:
            weights = evidence @ fault
            stable = before @ obs
            active = change.sum(2) @ pred
            returned = recovered @ obs
            joint = {
                tag: np.stack(
                    (same * stable, same * active, weights @ base, same * returned), 1
                )
                for tag, (base, same) in choices.items()
            }
            remaining = 8 - len(used)
            if len(choices) == 1 or remaining == 0:
                possible = {False: ranges}
            elif t < CUT:
                possible = {t in schedule: ranges}
            elif remaining == 32 - j:
                possible = {True: ranges}
            else:
                assert 0 < remaining < 32 - j
                possible = split(
                    np.stack((joint[0], joint[1]), axis=2), cost[j, remaining], ranges
                )
            for take, regions in possible.items():
                bit = archive[t] if take else None
                base, same = choices[bit]
                q = joint[bit]
                norm = q.sum()
                assert norm > 0
                old = before * (same * obs.sum(1) / norm)
                back = recovered * (same * obs.sum(1) / norm)
                change_next = change * (same * evidence[:, None] / norm)
                fault_next = fault * (evidence[:, None] * base.sum(1) / norm)
                if t == CUT - 1:
                    # Assign the change indicator before entering the following request.
                    for branch in (back, change_next, fault_next):
                        assert not branch[1].any()
                        branch[1] = branch[0]
                        branch[0] = 0
                back += ((change_next + fault_next) * exit_rate).sum(1)
                for branch in (change_next, fault_next):
                    branch[:, 1:] = branch[:, :-1] * (1 - exit_rate[:-1])
                    branch[:, 0] = 0.5 * h[0, t] * old
                old *= 1 - h[0, t]
                assert (
                    abs(
                        old.sum()
                        + back.sum()
                        + change_next.sum()
                        + fault_next.sum()
                        - 1
                    )
                    < 1e-10
                )
                nxt = curve
                if t >= CUT:
                    nxt = curve + [(q.sum(1) / norm).tolist()]
                ledger = used | {t: int(bit)} if take else used
                new.append((old, back, change_next, fault_next, ledger, regions, nxt))
        j += int(len(choices) > 1)
        nodes = new
    assert j == 32
    return [
        {"steps": list(v), "replies": list(v.values()), "ranges": r, "curve": c}
        for *_, v, r, c in nodes
    ]


def predict(curve, log):
    x = np.asarray(curve)
    z = np.exp(np.asarray(log))[..., None, None]
    q = x[:, 0] + z * x[:, 1]
    return q[..., 1] / q.sum(-1)


def audit(nodes):
    end = -16.0
    size = 0.0
    for lo, hi in sorted(v for node in nodes for v in node["ranges"]):
        assert lo <= end and hi >= lo
        end = max(end, hi)
        size += hi - lo
    assert end == 16 and abs(size - 32) < 1e-5
    return size - 32


def applied(s):
    # R1214 exponentiated a NumPy float32 scalar before scaling the float64 mass.
    assert np.float32(s).item() == s
    return math.log(float(np.exp(16 * np.float32(s)))) / 16


def verify(nodes, s, steps, p):
    log = 16 * float(s)
    valid = [
        n
        for n in nodes
        if n["steps"] == steps and any(a <= log <= c for a, c in n["ranges"])
    ]
    assert len(valid) == 1
    np.testing.assert_allclose(predict(valid[0]["curve"], log), p, rtol=0, atol=1e-10)


def path(args, h, price, old, signals, results):
    ref = old["active"]
    schedule = dict(zip(ref["steps"], ref["replies"], strict=True))
    archive = dict(zip(old["all"]["steps"], old["all"]["replies"], strict=True))
    nodes = expand(args, h, price["active"], schedule, archive)
    overlap = audit(nodes)
    assert all(len(n["steps"]) == len(n["replies"]) == 8 for n in nodes)
    p = np.array(ref["joint"])[CUT:, :, 1].sum(-1)
    verify(nodes, 0, ref["steps"], p)
    for k, s in signals.items():
        d = results[k]["D"]
        verify(nodes, applied(s), d["steps"], d["p"])
    for s in (-1.0, -0.1, 0.1, 1.0):
        used, z, _ = plan.policy.trace(
            *args,
            test.tilt(h, s),
            set(schedule),
            archive.__getitem__,
            "active",
            price,
            fixed_before=CUT,
        )
        verify(nodes, s, list(used), z[CUT:, :, 1].sum(1))
    return {"nodes": nodes, "overlap": overlap}


def prepare():
    original = b.fresh.read(plan.PATH)
    assert digest(original) == test.prev.LOCK
    direct = baseline.link(None, DIRECT)
    cost = b.fresh.read(plan.price.PATH)
    assert digest(cost) == plan.PRICES
    price = {"active": np.asarray(cost["prices"]["active"])}
    entries, key = plan.more.trial.load()
    assert key == plan.more.SOURCE
    rates, trained = plan.price.base.learn()
    assert trained == cost["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    paths = [None] * 128
    slot = baseline.trial.data.ORDER.index(("active", 32))
    for i, v in enumerate(plan.more.trial.versions):
        block, lane = divmod(i, 8)
        side, family = divmod(lane, 4)
        with plan.more.trial.rep.active(v):
            for j, (_, args, _) in enumerate(
                plan.price.paths(weights, entries[str(v)], family, 1)
            ):
                idx = ((block * 4 + family) * 8 + j) * 2 + side
                signals = {k: r[idx][slot] for k, r in direct["signals"].items()}
                paths[idx] = path(
                    args,
                    rates[3],
                    price,
                    original["paths"][idx],
                    signals,
                    direct["paths"]["active_32"][idx],
                )
        print(v, flush=True)
    return {"run": 1219, "source": test.prev.LOCK, "direct": DIRECT, "paths": paths}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
