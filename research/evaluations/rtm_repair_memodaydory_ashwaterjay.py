"""Test protected transfer decisions across single, null, inverted and pair mechanisms."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_dawnwillowgull as b
import rtm_repair_memodaydory_junehillchat as calib
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_springcoastlark as model
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h, t

SEEDS = range(200101001, 200101005)


def prepare(seed, k, history):
    mode = (0, 1, 2, 4)[(seed - 1 + k) % 4]
    R, F, law, port = b.w.world(seed, k, mode)
    (choice, n), full = model.measure(seed, R, port, False)
    alt, used = b.monitor(seed, R, port, True)
    ref = b.w.largest(b.w.fixed(seed, R, port))
    _, other = b.w.tables(R, F, history, None)
    for key, est in (("complete", full), ("complement", alt), ("reference", ref)):
        other[key] = model.apply(R, F, history, est)

    def score():
        first, second = b.w.wiring(seed)
        truth = None if mode == 2 else (first, mode == 1)
        if mode == 4:
            a0, b0 = sorted((first, second))
            truth = (
                6
                + int(
                    np.flatnonzero((model.PAIRS[0] == a0) & (model.PAIRS[1] == b0))[0]
                ),
                False,
            )
        return [
            int(choice == truth),
            int(full == truth),
            int(alt == truth),
            int(ref == truth),
            int(choice is not None and choice != truth),
        ]

    data = [0, n, int(choice is None), int(choice is not None and choice[1])]
    diag = [
        int(choice is not None and choice[0] >= 6),
        int(choice != full),
        int(alt is None),
        2 * used,
    ]
    return (
        (model.apply(R, F, history, choice), law, other),
        {"probe": data, "decisions": diag},
        score,
    )


def study_one(seed, k, trained, n, method=prepare, copy_rate=0.35):
    logger = {}
    tables = []
    controls = {}
    audit = []

    def build(z, i):
        pack, data, score = method(z, i, b.w.experience(z, i, copy_rate))
        logger.update(data)
        audit.append(score)
        controls.update(pack[-1])
        tables.extend(pack[2][key] for key in ("pooled", "observed", "plain"))
        return pack

    def read(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
        states = []
        for rec in (w, t.edit(w), w, t.edit(w)):
            wt = m.weights(rec, coef, act, y)
            states.append(model.e.constrained(v, trained[1][2], S, tables, wt))
        for idx in (0, 1):
            for x, y0 in zip(states[idx], states[idx + 2]):
                np.testing.assert_array_equal(x, y0)
        answer, ref, mask, pool, _ = states[0]
        pred.update(
            protected=answer, guarddirect=ref, guardedit=states[1][0], poolonly=pool
        )
        np.testing.assert_array_equal(
            mask,
            np.any(
                np.stack([pred[key] for key in ("pooled", "observed", "plain")])
                == g.public(v),
                axis=0,
            ),
        )
        for name, source in (
            ("guardcomp", "complement"),
            ("guardfull", "complete"),
            ("guardref", "reference"),
        ):
            score = a.c.mix(
                h.project(v, trained[1][2], controls[source]),
                m.weights(w, coef, act, y),
            )
            pred[name] = model.e.legacy.guard(
                score, np.where(mask, g.public(v), -1), g.public(v)
            )[0]
        logger["locks"] = [
            int((q & req).sum())
            for q in (
                mask,
                states[1][2],
                mask != states[1][2],
                answer != pred["memory"],
                answer != states[1][0],
                np.repeat(mask[::2] & mask[1::2], 2),
            )
        ]
        return logger

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        row["info"]["verification"] = audit[0]()
        for key in (
            "memory",
            "plain",
            "observed",
            "pooled",
            "poolonly",
            "guardcomp",
            "guardfull",
            "guardref",
        ):
            row["info"]["safe" + key] = calib.paired(
                target, groups, pred, "protected", key
            )
            if key in ("plain", "observed", "pooled"):
                assert row["info"]["safe" + key][3] == 0
        return row

    with (
        patch.object(m.initial_policy.base, "table", b.w.c.isolated.first),
        patch.object(a.c.b.a, "report", scored),
    ):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=read)


def trial(seed, k, trained, n=256):
    return study_one(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
