"""R9132. Estimate changed-site errors and end-task effects separately."""

import numpy as np
import rtm_repair_memodaybeliefline_data as data
from rtm_repair_memodayreflect_fit import labels


def grade(obs, act, truth):
    target = (obs["past"].repeat(2)[:, None] == truth) ^ np.array([False, True])[
        :, None, None
    ]
    actual = target ^ obs["change"].astype(bool).repeat(2, -1)[..., None, :, None]

    def count(pred):
        return np.count_nonzero(pred == actual[..., None, :, :, :], axis=(-3, -2, -1))

    internal = count(act["internal"])
    direct = count(act["direct"])
    erased = count(act["erased"][..., None, :, :, :])
    hits = np.concatenate([internal, direct[..., :1], erased, direct[..., 1:]], axis=-1)
    errors = (obs["decision"] != obs["change"][..., None, :]).sum(-1)
    draw = np.random.default_rng(913205).integers(16, size=(4096, 16))

    def stats(diff):
        samples = diff.mean(2)[draw].mean(1)
        return np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=0), 0, -1)

    gain = stats(hits[..., :1] - hits)
    reduction = stats(errors - errors[..., :1])
    h, e = hits.mean((0, 2)), errors.mean((0, 2))
    robust = e[0, 0] <= 0.25 and e[2, 1] - e[2, 0] >= 0.5 and reduction[2, 1, 0] > 0
    good = h[2, 0] - h[2, 1] >= 4 and gain[2, 1, 0] > 0 and h[0, 0] >= h[0, 1] - 4
    wins = (h[2, 0] - h[2] >= 8) & (gain[2, :, 0] > 0)
    return {
        "hits": hits[..., :7],
        "early": hits[..., 7],
        "errors": errors,
        "hitMean": h[:, :7],
        "errMean": e,
        "hitCI": gain[:, :7],
        "errCI": reduction,
        "earlyMean": h[:, 7],
        "earlyCI": gain[:, 7],
        "robust": np.array(robust),
        "useful": np.array(good),
        "unique": np.array(wins[[5, 6]].all()),
        "overall": np.array(wins[5:].all()),
    }


def report():
    return {
        "run": 9132,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9129, 9131)],
        "seed": 913205,
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": "Total hits/512 and incorrect directions/32. Intervals resample complete layouts. Hit CI soft minus each control, error CI other minus hard. Early is the separate depth-16 direct control.",
    }, grade(data.read(9129), data.read(9131), labels())


if __name__ == "__main__":
    data.io.save(data.file(9132, "score"), *report())
