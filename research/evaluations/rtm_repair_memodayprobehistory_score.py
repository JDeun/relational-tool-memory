"""R9336. Paired changes in relation decisions and answers at fixed probe cost."""

import numpy as np
import rtm_repair_memodayprobehistory_data as m


def resample(delta, freq):
    shape = delta.shape[1:]
    values = (freq @ delta.reshape(128, -1)) / 128
    ci = np.quantile(values, [0.025, 0.975], axis=0).T
    return delta.mean(0), ci.reshape(*shape, 2)


def grade(bank, live, decisions):
    sign = decisions["sign"]
    truth = bank["truth"][:, None, :, None]
    relation = (sign == truth).sum(-1)
    hits = (
        decisions["payoff"][
            :, :, np.arange(32) % 16, (sign < 0).astype(int), (truth < 0).astype(int)
        ]
        .sum(-1)
        .transpose(2, 3, 4, 5, 0, 1)
    )
    draws = np.random.default_rng(933601).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])

    def versus_global(x):
        return resample(x[:, :, :, 3] - x[:, :, :, 2], freq)

    gain, ci = versus_global(relation)
    change, bounds = versus_global(hits)
    main = hits[:, -1, :, 3]
    margin, interval = resample(main[..., :1] - main[..., 1:], freq)
    adopt = (gain[-1, 3] >= 2) & (ci[-1, 3, 0] > 0) & (ci[-1, :3, 0] >= -1).all()
    improve = (
        (change[-1, 3, :, 0] >= 8)
        & (bounds[-1, 3, :, 0, 0] > 0)
        & (bounds[-1, :3, :, 0, 0] >= -8).all(0)
    )
    internal = ((margin >= 8) & (interval[..., 0] > 0)).all((0, 2))
    return {
        "relation": relation,
        "hits": hits,
        "gain": gain,
        "ci": ci,
        "change": change,
        "bounds": bounds,
        "margin": margin,
        "interval": interval,
        "adopt": np.asarray(adopt),
        "improve": improve,
        "internal": internal,
        "meanUs": live["wall"].mean(0) / 1000,
        "p95Us": np.quantile(live["wall"], 0.95, axis=0) / 1000,
        "cpuUs": live["cpu"].mean(0) / 1000,
    }


def report():
    return {
        "run": 9336,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9333, 9334, 9335)],
        "seed": 933601,
        "layout": "Out of 32 matching relations and 512 answers. Local majority minus pooled for each history size. At longest history, local shared minus six matched controls per world and backbone.",
    }, grade(*(m.read(n) for n in (9333, 9334, 9335)))


if __name__ == "__main__":
    m.io.save(m.file(9336, "score"), *report())
