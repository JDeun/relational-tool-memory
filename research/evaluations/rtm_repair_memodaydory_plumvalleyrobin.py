"""Carry uncertainty about the orientation of a historical relation through the update."""

import json

import numpy as np
import rtm_repair_memodaydory_hollycreekauk as edits
import rtm_repair_memodaydory_mapleislejay as model
from rtm_repair_memodaydory_mapleislejay import core, gate

SEEDS = range(211101001, 211101005)
EDITS = ("oneold", "manyold", "negateall")


def flipped(seed, k):
    return bool((seed - 1 + k // 4 + seed // 100000) % 2)


def device(seed, k, old=False, regime=None):
    R, F, M, law, ask, check = model.device(seed, k, old, regime)
    if old and flipped(seed, k):

        def reversed_port(x, j):
            return -ask(x, j)

        return R, F, M, law, reversed_port, check
    return R, F, M, law, ask, check


def center(state, old, events, dense=False):
    x, r, y = events
    t = 1.0 - 2.0 * state["M"][r, old[0] - 1]
    g = model.u.p.context(state["R"])[1][r]
    A = gate.net.design(x)[:, old[1]] * g[:, None]
    Z = np.column_stack((A, A * t[:, None]))
    if dense:
        return np.linalg.solve(Z.T @ Z + 3 * np.eye(4), Z.T @ y)
    U = Z @ model.H.T / 2
    return ((y @ U) / (3 + (U * U).sum(0))) @ model.H / 2


def evaluate(R, F, M, obs, old, b, dense=False, trust=0.8, stay=False):
    h = gate.Features(R, M, obs, dense)
    ids, p = model.hypotheses(old)
    if stay:
        p.fill(0.0)
        p[0] = 0.8
    pos, plus = model.solve(h, ids, dense, b)
    neg, minus = model.solve(h, ids, dense, -b)
    q, w, _ = model.combine(
        h,
        np.vstack([ids, ids]),
        np.r_[trust * p, (1 - trust) * p],
        np.vstack([pos, neg]),
        np.r_[plus, minus],
    )
    return (
        *model.select(F, M, q),
        np.r_[w[:48] + w[48:96], w[96:]],
        w[:48].sum(),
        w[48:96].sum(),
    )


def prepare(state):
    x, r, y = state["events"]
    ledger = edits.Ledger(state["R"], state["M"], (x, r, y))
    state["old"] = edits.winner(ledger.C)
    state["ledger"] = ledger


def interpret(key, state, R, F, M, obs, dense=False):
    old = state["old"]
    if key == "unsignedfree":
        return model.transfer(R, F, M, obs, old, dense)
    b = center(state, old, state["events"], dense)
    z, chosen, w, plus, minus = evaluate(
        R, F, M, obs, old, b, dense, stay=key == "static"
    )
    if key == "active" and not dense:
        state.update(plus=plus, minus=minus, b=b)
    return z, chosen, w


def extend(state, alt, info):
    log = state["ledger"]
    x, r, y = state["events"]
    current = state["R1"], state["F1"], state["M1"], state["obs"]
    C = log.C.copy()
    original = state["old"]
    b = state["b"]
    alt["unsigned"] = model.transfer(*current, original)[0]
    alt["balanced"] = evaluate(*current, original, b, trust=0.5)[0]
    alt["onlypositive"] = evaluate(*current, original, b, trust=1.0)[0]
    stats = []
    for key, s in zip(EDITS, (slice(1), slice(256), slice(768)), strict=True):
        for step in range(3):
            old = log.flip(s)
            new = y.copy()
            if step != 1:
                new[s] *= -1
            check = edits.Ledger(state["R"], state["M"], (x, r, new))
            edits.check(old, edits.winner(check.C))
            np.testing.assert_array_equal(check.C, log.C)
            np.testing.assert_array_equal(log.y, new)
            vec = center(state, old, (x, r, log.y))
            ref = center(state, old, (x, r, new), True)
            z, (ids, c), w, _, _ = evaluate(*current, old, vec)
            exact, (idx, d), w0, _, _ = evaluate(*current, old, ref, True)
            np.testing.assert_array_equal(ids, idx)
            for u, v in [(vec, ref), (c, d), (w, w0), (z, exact)]:
                np.testing.assert_allclose(u, v, atol=2e-12, rtol=0.0)
            if step == 0:
                first = old, vec, ids, c, z, w, log.C.copy()
                alt[key] = z
                alt["external" + key] = exact
                stats.extend(
                    [
                        int(np.count_nonzero(y[s])),
                        int(old[0] != original[0]),
                        int(set(old[1]) != set(original[1])),
                        int(set(ids) != set(state["ids"])),
                        int(np.count_nonzero(abs(z - state["z"]) > 1.0e-10)),
                    ]
                )
                if key == "negateall":
                    np.testing.assert_array_equal(vec, -b)
                    np.testing.assert_allclose(
                        alt["balanced"],
                        evaluate(*current, old, vec, trust=0.5)[0],
                        atol=2e-12,
                        rtol=0.0,
                    )
            else:
                gold = (
                    (
                        original,
                        b,
                        state["ids"],
                        state["coef"],
                        state["z"],
                        state["w"],
                        C,
                    )
                    if step == 1
                    else first
                )
                edits.check(old, gold[0])
                for actual, reference in zip(
                    (vec, ids, c, z, w, log.C), gold[1:], strict=True
                ):
                    np.testing.assert_array_equal(actual, reference)
                alt[("undo" if step == 1 else "again") + key] = z
        log.flip(s)
        np.testing.assert_array_equal(log.C, C)
    info["edits"] = stats


def check(target, groups, pred, kw, record, state):
    record["compare"].extend(["unsigned", "balanced", "onlypositive", *EDITS])
    held = record["req"] & record["held"] & groups.astype(bool)
    impact = []
    for key in EDITS:
        for x in ("external", "again", "undo"):
            np.testing.assert_array_equal(
                pred[x + key], pred["protected" if x == "undo" else key]
            )
        change = pred[key] != pred["protected"]
        impact.extend(
            [int(change.sum()), int((change & held).sum()), int(change.any())]
        )
    kw["info"]["impact"] = impact
    kw["info"]["belief"] = [round(1.0e6 * state[x]) for x in ("plus", "minus")]


def trial(seed, k, trained, rate, n=256):
    row = model.compare(
        seed,
        k,
        trained,
        rate,
        n,
        environment=device,
        controls=("unsignedfree",),
        interpret=interpret,
        augment=prepare,
        extend=extend,
        after=check,
    )
    row["info"]["polarity"] = [int(flipped(seed, k)), int(not flipped(seed, k))]
    return row


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
