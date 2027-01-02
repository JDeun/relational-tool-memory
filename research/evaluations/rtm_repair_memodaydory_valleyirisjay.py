"""Learn which settings on available rows reduce uncertainty on withheld rows."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_palesprucetern as fast
from rtm_repair_memodaydory_hillbanksnipe import a, h, u
from rtm_repair_memodaydory_palesprucetern import gate, ranked, sensor
from rtm_repair_memodaydory_willowdawntern import stream

SEEDS = range(208901001, 208901005)
joint = gate.rel.joint
net = gate.rel.net
GRID = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(bool)
collect0 = u.collect
circuit0 = gate.rel.circuit
past0 = u.past
target0 = h.target


def plan(seed, R):
    gap = u.p.context(R)[1]
    rng = stream(seed, 31)
    order = rng.permutation(len(gap))
    held = np.zeros(len(gap), bool)
    held[order[: len(order) // 4]] = True
    live = np.flatnonzero(~held)
    top = live[np.argsort(-gap[live], kind="stable")[: (len(live) + 1) // 2]]
    special = rng.choice(top, 96)
    draw = stream(seed, 10)
    bits = draw.choice([False, True], size=(384, 6))
    rows = draw.choice(live, 384)
    return held, bits, rows, special


def support(R, attr, obs, prior):
    tags = joint.c.b.augment(attr)
    levels = joint.paired(R, tags, obs)
    energy = sum(p[0] for p in levels) / 1.68
    energy[prior] += np.log(7.0)
    ids = ranked.retain(energy, 64)
    group, ix = np.unravel_index(ids, energy.shape)
    weights = energy[group, ix]
    i, j = joint.I[ix], joint.J[ix]
    coef = np.array([[l[group, ix], r[group, ix]] for _, l, r in levels])

    def response(bits, rows):
        X = net.design(bits)
        side = tags[rows[:, None], group].astype(int)
        col = np.arange(len(group))
        return (coef[side, 0, col] * X[:, i] + coef[side, 1, col] * X[:, j]).clip(
            -0.98, 0.98
        )

    return weights, response


def normalize(logit):
    v = np.exp(logit - logit.max())
    return v / v.sum()


def utility(outcome, question, prob, mass, gap):
    expected = question @ prob
    cov = (question * prob) @ (outcome - (outcome @ prob)[:, None]).T
    norm = mass**2 - (gap * expected) ** 2
    return (cov * cov).sum(1) * np.divide(
        mass * gap**2, norm, out=np.zeros_like(norm), where=norm > 0.0
    )


def update(logit, response, mass, gap, signs):
    likelihood = mass[:, None] + response * (gap * signs)[:, None]
    return logit + np.log(
        np.where(signs[:, None] == 0, 1.0, likelihood).clip(1.0e-15)
    ).sum(0)


def acquire(seed, R, F, attr, ask, prior, policy="active"):
    held, bits, rows, special = plan(seed, R)
    if policy != "uniform":
        rows[288:] = special
    y = np.empty(384, int)
    y[:288] = ask(bits[:288], rows[:288])
    gap = u.p.context(R)[1]
    mass = np.sort(R.reshape(len(held), -1), axis=1)[:, -2:].sum(1)
    improvements = []
    if policy == "active":
        logit, response = support(R, attr, (bits[:288], rows[:288], y[:288]), prior)
        outcome = response(F.reshape(-1, 6)[held], np.flatnonzero(held))
        for t in range(288, 384, 16):
            sl = slice(t, t + 16)
            which = rows[sl]
            repeated = np.repeat(which, 64)
            questions = response(np.tile(GRID, (16, 1)), repeated)
            score = utility(
                outcome, questions, normalize(logit), mass[repeated], gap[repeated]
            ).reshape(16, -1)
            idx = score.argmax(1)
            improvements.extend(score.max(1) - score.mean(1))
            bits[sl] = GRID[idx]
            y[sl] = ask(bits[sl], which)
            logit = update(
                logit, response(bits[sl], which), mass[which], gap[which], y[sl]
            )
    else:
        assert policy in ("uniform", "matched")
        y[288:] = ask(bits[288:], rows[288:])
    assert not held[rows].any()
    return (
        (bits, rows, y),
        held,
        [
            int(held.sum()),
            len(held),
            len(np.unique(rows)),
            len(np.unique(rows[288:])),
            int(np.rint(1e6 * sum(improvements))),
            int(np.rint(1e6 * gap[rows[288:]].sum())),
        ],
    )


def grouped(target, pred, mask):
    return int(mask.sum()), int(((pred == target) & mask).sum())


def delta(target, x, y, mask):
    return [
        int(t.sum())
        for t in [
            mask & (x == target) & (y != target),
            mask & (x != target) & (y == target),
        ]
    ]


def remember(target, groups, pred, kw, state):
    req = state["req"]
    held = state["held"]
    mask = req & groups.astype(bool)
    valid = mask & held
    seen = mask & ~held
    stat = []
    for take in (valid, seen):
        stat.extend(grouped(target, pred["protected"], take))
        for key in state["compare"]:
            stat.extend(delta(target, pred["protected"], pred[key], take))
    kw["info"]["unseen"] = stat


def independent(
    trained,
    rate,
    seed,
    k,
    n,
    policy,
    cache,
    last,
    acquire_fn=acquire,
    choose=None,
    extra=None,
):
    record = {}

    def source(s, k, old=False, regime=None):
        R, F, attr, law, ask, audit = circuit0(s, k, old, regime)
        if not old:
            record.update(F=F, attr=attr)
        return R, F, attr, law, ask, audit

    def history(s, k):
        prior, events = past0(s, k)
        record.update(prior=prior)
        return prior, events

    def collect(s, R, ask, n=384, child=10):
        if child != 10:
            return collect0(s, R, ask, n, child)
        assert n == 384 and s == seed
        obs, held, stats = acquire_fn(
            s, R, record["F"], record["attr"], ask, record["prior"], policy
        )
        record.update(obs=obs, mask=held, trace=stats)
        return obs

    def grade(task, s, law):
        if s == seed + 12000:
            uid = (~task._stay).astype(int) * law.shape[1] + task._episode.task.target(
                task._episode.w
            )
            record.update(held=record["mask"][uid])
        return target0(task, s, law)

    observer = gate.observe

    def observe(x, kind, req, v, op, wt, views, policy, call):
        out = observer(x, kind, req, v, op, wt, views, policy, call)
        tape.update(request=req, ids=out[3], actions=out[4], reply=out[5])
        return out

    old = a.c.b.a.report

    def score(target, groups, pred, **kw):
        if "protected" in pred:
            tape["pick"] = pred["protected"].copy()
            record["req"] = tape["request"]
            if last:
                record["compare"] = list(cache)
                for key, ref in cache.items():
                    pred[key] = ref["answer"]
                    np.testing.assert_array_equal(record["mask"], ref["mask"])
                    np.testing.assert_array_equal(record["req"], ref["req"])
                    np.testing.assert_array_equal(
                        ref["answer"][~record["req"]], pred["protected"][~record["req"]]
                    )
                    x, r, y = record["obs"]
                    x0, r0, y0 = ref["obs"]
                    same = (r == r0) & (x == x0).all(1)
                    assert same[:288].all()
                    if key == "matched":
                        np.testing.assert_array_equal(r, r0)
                    np.testing.assert_array_equal(y[same], y0[same])
                    agreement = ranked.shared(ref["tape"], tape)
                    kw["info"]["vs" + key] = [
                        int(same.sum()),
                        int((r == r0).sum()),
                        *agreement,
                        *ref["trace"],
                        *ref["timing"],
                        *ref["cost"],
                    ]
                kw["info"]["sample"] = record["trace"]
                if extra is not None:
                    extra(target, groups, pred, kw, record)
                remember(target, groups, pred, kw, record)
            else:
                cache[policy] = {
                    "answer": pred["protected"].copy(),
                    "tape": tape,
                    "req": record["req"],
                    "mask": record["mask"],
                    "obs": record["obs"],
                    "trace": record["trace"],
                    "timing": kw["info"]["timing"],
                    "cost": kw["info"]["calls_pair"],
                }
        return old(target, groups, pred, **kw)

    tape = {}
    log = []
    if choose is None:
        choose = ranked.controller(True)
    with (
        patch.object(gate.rel, "circuit", source),
        patch.object(u, "past", history),
        patch.object(u, "collect", collect),
        patch.object(h, "target", grade),
        patch.object(a.c.b.a, "report", score),
        patch.object(gate, "dispatch", fast.verified(log)),
        patch.object(gate, "observe", observe),
    ):
        out = sensor.trial(seed, k, trained, rate, n, choose)
    out["info"]["fusion"] = log
    return out


def trial(seed, k, trained, rate, n=256):
    cache = {}
    base = {
        p: independent(trained, rate, seed, k, n, p, cache, False)
        for p in ("uniform", "matched")
    }
    result = independent(trained, rate, seed, k, n, "active", cache, True)
    for key in cache:
        assert result["scores"][key][0] == base[key]["scores"]["protected"][0]
    return result


def batch(seed, run=trial):
    trained = a.c.fit(seed + 50)
    rate = sensor.learn(seed)
    return [
        list(gate.d.WIDTH),
        [run(seed + 100 * k, k, trained, rate) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
