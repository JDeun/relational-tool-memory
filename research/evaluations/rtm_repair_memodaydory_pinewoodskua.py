"""Separate resumed computation from the retained posterior."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelpineauk as a
import rtm_repair_memodaydory_rubycoastrobin as base
import torch
from rtm_repair_memodaydory_beechlaketern import select
from rtm_repair_memodaydory_hazelpineauk import (
    Adjust,
    classify,
    duplicate,
    evaluate,
    initial,
    make_bank,
    moments,
    pending,
    prepare,
    q,
    recover,
    release,
    schedule,
    score,
    snapshot,
    transfer,
    transition,
    votes,
    x,
)
from rtm_repair_memodaydory_riverfirtern import cell
from rtm_repair_memodaydory_rubycoastrobin import forward, routes

SEEDS = range(326101001, 326101009)
KEYS = ("memory", "wide", "calculator")


def train(first, coef, n=8):
    return base.train(first, coef, n)


class State(base.State):
    force = None
    probe = False
    alternative = None

    def read(self, features):
        if not self.probe and self.force is None:
            return super().read(features)
        w, pol = self.w, self.policy
        h = np.broadcast_to(self.h, (9, 4))

        def answer(g):
            return cell(features, h, a.signed(w, g), "memory")[0]

        self.before = float(abs(h).max())
        self.center = answer(0.0)
        if self.force is not None:
            self.gain = self.force
        else:
            f, _, p, _ = features
            dp = answer(1.0) - self.center
            dm = answer(-1.0) - self.center
            phi = np.array(
                [
                    1.0,
                    f[0, 1],
                    p @ p,
                    abs(f[:, 3]).sum(),
                    self.center.max(),
                    abs(dp).sum(),
                    abs(dm).sum(),
                    dp @ dm,
                ]
            )
            self.gain = select(phi @ pol)
        self.other = answer(
            -self.gain if self.alternative is None else self.alternative
        )
        self.w, self.policy = a.signed(w, self.gain), None
        try:
            return super().read(features)
        finally:
            self.w, self.policy = w, pol


def fresh(p, ar, models, key):
    w, mode, ratio = routes()[key]
    g = State(p, ar, models["adjust"], models[w], mode, ratio)
    g.probe = True
    return g


def points(rows, keys):
    result = []
    for r in rows:
        stats = q.a.summary([r], tuple(dict.fromkeys(["memory", "direct", *keys])))
        result.append(
            [
                [int(stats["scores"][k][2]), int(stats["diag"]["brier_" + k])]
                for k in keys
            ]
        )
    return result


class History:
    def __init__(self, p, ar, models, bank):
        self.empty = {k: fresh(p, ar, models, k) for k in KEYS}
        self.desc = {k: [] for k in KEYS}
        for k in KEYS:
            bank[k].probe = True

    def step(self, t, obs, bank, pred):
        for k in KEYS:
            g = bank[k]
            z = self.empty[k]
            z.force = 0.0
            z.alternative = g.gain
            pred[k + "_zero"] = z.see(*obs)
            pred[k + "_prior"] = z.other
            pred[k + "_now"] = g.center
            pred[k + "_opp"] = g.other
            self.desc[k].append([g.gain, float(g.center.max()), g.before])
            if t and self.desc[k][-2][0] == 0:
                assert g.before == 0
            if not g.gain:
                assert abs(pred[k] - g.center).max() < 1e-10

    def finish(self, out, rows):
        out["reuse"] = {
            k: [
                self.desc[k],
                points(rows, [k, k + "_now", k + "_prior", k + "_zero", k + "_opp"]),
            ]
            for k in KEYS
        }
        assert (
            np.max(abs(np.array(out["gains"]) - np.array(self.desc["memory"])[:, 0]))
            < 1e-10
        )


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    assign=schedule,
    paths_fn=routes,
    cls=State,
    execute=forward,
    observer=History,
):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    paths = paths_fn()
    bank = make_bank(p, ar, models, paths, cls)
    bank["calibrated"] = Adjust(p, ar, models["calibrated"], "adjust")
    fixed = moments(p)
    ref = bank["memory"]
    monitor = observer(p, ar, models, bank)
    entries = []
    prob = []
    fractions = []
    alternative = 0.0
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        monitor.step(t, (row, mask, pack), bank, pred)
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        y = pred["memory"]
        fractions.append(float(ref.ratio))
        alternative -= float(np.log(bank["half"].evidence))
        if t == 0:
            assert np.array_equal(y, pred["disable"]) and np.array_equal(
                y, pred["nofeed"]
            )
        prob.append(ref.belief)
        nll -= float(np.log(ref.evidence))
        entries.append((row, mask, pack, pred, snapshot(ref, y, ref.h)))
    error = max(error, duplicate(p, ar, entries, models, paths, execute))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})

    out["later"] = q.a.summary(rows[1:], tuple(entries[0][3]))
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = recover(clean, coef, models, True, entries, paths, cls)
    assert before == recover(
        ar, coef, models, False, entries, paths, cls
    ) and good == recover(clean, coef, models, True, entries, paths, cls)
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
        alternative=alternative,
        fractions=fractions,
    )
    out["_pending"] = pending(p, ar, entries)
    data, values, tags = out["_pending"]
    assert np.array_equal(values[tags.index("identity")], values[tags.index("doff")])
    gates = []
    execute(
        data,
        models["adjust"],
        torch.from_numpy(models["gated"]),
        "scalar",
        1.0,
        gates=gates,
    )
    gains = [z.item() for z in gates]
    out["gains"] = gains
    monitor.finish(out, rows)
    return out


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
