"""Isolate the first eligible direction without leaking latent state or later prompts."""

import json

import numpy as np
import rtm_repair_memodaydory_spruceheathfinch as z
import rtm_repair_memodaydory_swiftelmchat as tools
from rtm_repair_memodaydory_orchidvaleauk import (
    Endpoint,
    ReadOnly,
    draw,
    edges,
    g,
    m,
    query,
    r,
    t,
)
from rtm_repair_memodaydory_orchidvaleauk import z as clock
from rtm_repair_memodaydory_spruceheathfinch import a, b, d, e, f, h, j, rank, u

SEEDS = range(276101001, 276101009)


class Audit:
    def __init__(self):
        self.__entries = []

    def add(self, service, mode):
        self.__entries.append((service, mode))

    def read(self):
        if len(self.__entries) != 24 or not all(
            service.done for service, _ in self.__entries
        ):
            raise RuntimeError("grade the complete history first")
        return [mode for _, mode in self.__entries]


def release(seed, k, pattern, interrupt, audit):
    block = 4
    left_edge, right_edge = m.window(seed, block, k)
    if not interrupt:
        left_edge = 25
    turn, latest = edges(seed, k)
    first, second = a.wiring(seed)
    links = first
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = first if pattern == "return" else first[[0, 1, 4, 3, 2, 5]]
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        audit.add(s, mode)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if left_edge <= n + 1 < right_edge else prob):
            mode ^= 1


def random_bit(seed, k):
    return int(a.stream(seed, 101, k).integers(2))


def features(state, coef, signs, pre, event):
    gm = z.marginal(state)
    assert np.array_equal(pre[2][:, 0], pre[2][:, 1])
    # Integrate both hypothetical responses with no access to the endpoint.
    expect = []
    for bit in range(2):
        total = 0.0
        for y in range(2):
            ev = pre[2][:, 0, y].sum(2)
            nxt = z.advance(state, ev, [*signs, bit], coef)
            total += (gm * ev).sum() * z.marginal(nxt).sum(0).max()
        expect.append(total)
    return np.array(
        [
            1.0,
            event[0].flag,
            event[4][2],
            len(signs) / 24,
            state[0].sum(),
            gm.sum(0)[1] - 0.5,
            gm.sum(1).max(),
            expect[1] - expect[0],
        ]
    )


def replay(trace, state, coef, model, flip):
    signs, out = [], []
    for n, (info, bit) in enumerate(trace):
        gm = z.marginal(state)
        prob = h.predict(e.posterior(gm, info[0]), info, model)["memory"]
        signs.append(bit ^ int(n == flip))
        state = z.advance(state, info[0], signs, coef)
        out.append((state, prob, gm.sum(0)))
    return out


def check(trace, start, coef, model, ref, when):
    pivot = when if when is not None else 8
    damaged = replay(trace, start, coef, model, pivot)
    for n in range(pivot + 1):
        assert np.array_equal(damaged[n][1], ref[n][1])
    for flip in (None, pivot, None):
        restored = replay(trace, start, coef, model, flip)
        for (s, p, mass), (st, q, prior) in zip(
            restored, damaged if flip is not None else ref, strict=True
        ):
            assert all(x.tobytes() == y.tobytes() for x, y in zip(s, st, strict=True))
            assert p.tobytes() == q.tobytes() and np.array_equal(mass, prior)
    return damaged


def live(seed, k, kind, interrupt, params, weights, model, policy=None, verify=True):
    laws, start, coef = z.start(params, k % 2)
    state = start
    full = j.prepare(params, k % 2)[1] if verify else None
    signs, logs, ref, trace = [], [], [], []
    audit = Audit()
    when = chosen = base = x = None
    certified = 0
    for n, event in enumerate(release(seed, k, kind, interrupt, audit)):
        gm = z.marginal(state)
        pre = tools.prepare(event, laws, gm)
        q = pre[-1]
        i = rank(q.max(2).sum(1))
        if when is None and 8 <= n <= 20 and i == 0:
            when = n
            base = event[3][0]
            x = features(state, coef, signs, pre, event)
            chosen = random_bit(seed, k) if policy is None else int(policy(x, base))
            assert chosen in (0, 1)
            i = event[3][:2].index(chosen)
        row, known = tools.observe(event, pre, i)
        info = d.inputs(row, pre[2], known, weights)
        post = e.posterior(gm, row[3])
        probs = h.predict(post, info, model)
        if n == when:
            other_row = (row[0], None, 1 - i, row[3], *row[4:])
            alt = u.visible(other_row, event[1], event[4])
            assert all(
                np.array_equal(left, right)
                for left, right in zip(alt, known, strict=True)
            )
        decision = z.certify(post, known[0], probs["analytic"], model[0])
        if decision is not None:
            assert decision == rank(probs["memory"])
            certified += 1
        direct = probs["direct"]
        if verify:
            external = j.marginal(full)
            explicit = j.votes(pre[2], row[5], external, True)
            assert np.max(abs(q - explicit)) < 1e-11
            assert rank(explicit.max(2).sum(1)) == (0 if n == when else i)
            direct = h.predict(e.posterior(external, row[3]), info, model)["direct"]
        assert (
            rank(probs["memory"]) == rank(direct)
            and abs(probs["memory"] - direct).max() < 1e-11
        )
        pred = {
            "memory": probs["memory"],
            "direct": direct,
            "analytic": probs["analytic"],
            "erased": probs["erased"],
            "opposite": probs["opposite"],
            "neural": probs["neural"],
            "output_fixed": probs["residual"],
            "table_fit": probs["table_fit"],
        }
        logs.append((row, pred))
        signs.append(row[6])
        state = z.advance(state, row[3], signs, coef)
        if verify:
            full = j.update(full, row[3], signs, coef, "direct")
            assert abs(z.expand(state) - full).sum() < 1e-10
        trace.append((info, row[6]))
        ref.append((state, pred["memory"], gm.sum(0)))
    bad = check(trace, start, coef, model, ref, when) if verify else ref
    return {
        "logs": logs,
        "ref": ref,
        "bad": bad,
        "when": when,
        "chosen": chosen,
        "base": base,
        "x": x,
        "audit": audit,
        "certified": certified,
        "trace": trace,
    }


def grade(seed, k, kind, interrupt, path):
    ref, bad = path["ref"], path["bad"]
    report = u.score(seed, k, kind, path["logs"], [(state, p) for state, p, _ in bad])
    truth = path["audit"].read()
    report["interrupt"] = interrupt
    report["damaged_answers"] = sum(
        rank(p) != rank(q) for (_, p, _), (_, q, _) in zip(ref, bad, strict=True)
    )
    report["certified"] = path["certified"]
    when = path["when"]
    if when is None:
        report["window"] = None
        return report
    slots = []
    for n in range(when, when + 4):
        row, preds = path["logs"][n]
        target = row[4].index(row[1].checked)
        mode = truth[n]
        prior = ref[n][2]
        slots.append(
            [int(rank(preds[name]) == target) for name in ("memory", "analytic")]
            + [
                int(rank(prior) == mode),
                int(abs(prior[1] - bad[n][2][1]) > 1e-6),
                int(rank(ref[n][1]) != rank(bad[n][1])),
                round(1e9 * float((prior[1] - mode) ** 2)),
            ]
        )
    report["window"] = {"arm": path["chosen"], "base": path["base"], "slots": slots}
    return report


def trial(seed, k, kind, interrupt, params, weights, model):
    path = live(seed, k, kind, interrupt, params, weights, model)
    return grade(seed, k, kind, interrupt, path)


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    return [
        trial(
            seed, k, u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, params, weights, model
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
