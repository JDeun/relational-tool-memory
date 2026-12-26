"""R9369. Cross histories and bilingual contexts in the paired bootstrap."""

import numpy as np
import rtm_repair_memodayconfidencelog_fit as log
import rtm_repair_memodayconfidencepair_data as m


def diagnostics(raw):
    hook = raw["intervention"]
    ends = max(
        abs(raw["combined"][:, w] - raw["z"][s]).max() for w, s in [(0, 1), (8, 0)]
    )
    unrelated = all(
        (a[:, 0] == 0).all() and (a[:, 1] == a[:, 2]).all()
        for a in (raw["general"], raw["unbound"])
    )
    return (
        unrelated
        and (hook[:, 1] == 0).all()
        and (raw["check"][:, 1] == 0).all()
        and max(
            ends, abs(hook).max(), abs(raw["errors"]).max(), abs(raw["check"]).max()
        )
        <= 1e-4
    )


def flags(gain, ci, stable):
    low = ci[..., 0]
    replace = (
        stable
        & (gain[:, 2] >= 8)
        & (low[:, 2] > 0)
        & (gain[:, 1] >= 24)
        & (low[:, 1] > 0)
        & (low[:, 5] >= -4)
    )
    allocation = stable & (gain[:, 11] >= 1) & (low[:, 11] > 0)
    others = [3, 4, 5, 6, 7, 8, 9, 10, 12, 13]
    superior = replace & ((gain[:, others] >= 8) & (low[:, others] > 0)).all(1)
    return {
        "stable": stable,
        "replace": replace,
        "allocation": allocation,
        "superior": superior,
    }


def report():
    conf = log.read(9363)
    actual = (log.read(9361)["truth"][:, :, None, :] < 0).astype(int)
    labels = m.focus.labels(m.read(9365)["index"]).reshape(16, 16, 2)
    scores = m.read(9368)["scores"]
    payoff = ((scores[..., None] > 0) == labels).sum(-2)
    sel = (conf["sign"] < 0).astype(int)
    levels = conf["level"]
    rotated = np.roll(levels.reshape(128, 6, 5, 2, 16), -1, axis=-1).reshape(
        levels.shape
    )
    contexts = np.arange(32) % 16
    hits = np.empty((2, 14, 128, 6, 5), dtype=np.int64)
    contributions = np.empty((2, 14, 128, 16))
    for i in range(14):
        level = rotated if i == 11 else levels
        outcome = payoff[:, i][:, sel, level - 4, contexts, actual]
        x = outcome.reshape(2, 128, 6, 5, 2, 16).sum(4)
        hits[:, i] = x.sum(-1)
        contributions[:, i] = x[:, :, :, :3].mean((2, 3))
    diff = contributions[:, :1] - contributions
    gain = diff.sum(-1).mean(-1)
    rng = np.random.default_rng(936901)

    def counts(n):
        return np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        )

    samples = np.einsum(
        "bh,maht,bt->bma", counts(128) / 128, diff, counts(16), optimize=True
    )
    ci = np.quantile(samples, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    restored = all(np.array_equal(a[:, :, 1], a[:, :, 4]) for a in (sel, levels))
    stable = np.array([restored and diagnostics(m.read(n)) for n in (9366, 9367)])
    return {
        "run": 9369,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9361, 9363, 9365, 9366, 9367, 9368)],
        "seed": 936901,
        "layout": "Correct per 512 by model, arm, history, environment and phase. Candidate minus comparator in phases 0 to 2. Crossed 95 percent intervals.",
    }, dict(hits=hits, gain=gain, ci=ci, **flags(gain, ci, stable))


if __name__ == "__main__":
    m.io.save(m.file(9369, "score"), *report())
