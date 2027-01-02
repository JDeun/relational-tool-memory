"""R9433. Separate panel coverage, posterior choice and frozen-reader effects."""

import numpy as np
import rtm_repair_memodayblindrank_data as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayprobehistory_score import resample


def outcomes(tick, truth):
    weights = panel.read(9392)["scores"][:, [0, 1, 2, 4, 12]]
    labels = panel.pair.focus.labels(panel.read(9386)["index"]).reshape(16, 16, 2)
    payoff = ((weights[..., None] > 0) == labels).sum(-2)
    values = np.empty((2, 5, *tick.shape[:-1]), np.int16)
    side = (tick < 4).astype(int)
    level = abs(tick.astype(int) - 4)
    expected = (truth < 0).astype(int)
    for model, reader in np.ndindex(2, 5):
        values[model, reader] = payoff[model, reader][
            side, level, np.arange(32) % 16, expected
        ].sum(-1)
    return values


def evaluate(bank, raw, policy):
    tick = policy["tick"]
    truth = bank["truth"][:, :, None, None, None, :]
    correct = np.where(tick == 4, 0.5, (tick > 4) == (truth > 0))
    relation = correct.sum(-1)
    hits = outcomes(tick, truth)
    rng = np.random.default_rng(943301)
    freq = np.stack(
        [np.bincount(row, minlength=128) for row in rng.integers(128, size=(4096, 128))]
    )
    mean = relation[:, :, :, :2].mean(3)
    best = mean[:, :, 3, 5]
    contrast = np.concatenate(
        [best[..., None] - mean[:, :, :2, 5], best[..., None] - mean[:, :, 3, 2:5]],
        axis=-1,
    )
    gain, ci = resample(contrast.mean(1), freq)
    delta, interval = resample(contrast, freq)
    focus = correct[:, :2, :, :2, 5].mean((1, 3))
    hidden = np.take_along_axis(focus, bank["rank"][:, None, 8:16], axis=2).sum(-1)
    # Compare on exactly the unprobed intersection. Sum of additional correct
    # sites and common support are separate to avoid misaligned denominators.
    common = []
    details = correct[:, :, :, :2, 5].mean(3)
    for a in (0, 1, 2):
        mask = np.ones((128, 32), bool)
        np.put_along_axis(mask, bank["sample"][:, a], False, axis=-1)
        np.put_along_axis(mask, bank["sample"][:, 3], False, axis=-1)
        unseen = ((details[:, :, 3] - details[:, :, a]) * mask[:, None, :]).sum(-1)
        common.append(np.column_stack([mask.sum(1), unseen]))
    byhistory = hits[:, :, :, :, 3, :2, 5].mean((3, 4)).transpose(2, 0, 1)
    model, bounds = resample(byhistory[:, :, :1] - byhistory[:, :, 1:], freq)
    restored = all(
        np.array_equal(x[..., :2, :], x[..., 2:, :])
        for x in (raw["observed"], relation, hits)
    ) and np.array_equal(tick[:, :, :, :2], tick[:, :, :, 2:])
    allocation = (
        restored
        and min(gain[:2]) >= 0.5
        and min(ci[:2, 0]) > 0
        and hidden[:, 3].mean() >= 6
    )
    read = (
        restored
        and min(gain[2:]) >= 0.25
        and min(ci[2:, 0]) > 0
        and min(interval[:, 2, 0]) >= -1
    )
    internal = restored and model.min() >= 8 and bounds[..., 0].min() > 0
    return {
        "relation": relation,
        "hits": hits,
        "gain": gain,
        "ci": ci,
        "delta": delta,
        "interval": interval,
        "hidden": hidden,
        "unseen": np.stack(common, axis=1),
        "model": model,
        "bounds": bounds,
        "restored": np.asarray(restored),
        "allocation": np.asarray(allocation),
        "reader": np.asarray(read),
        "internal": np.asarray(internal),
    }


def report():
    return {
        "run": 9433,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9386, 9392, 9430, 9431, 9432)],
        "seed": 943301,
        "layout": "Relation matches by history, world, sample, phase, arm. Hits prepend backbone and reader [inside,avgX,avgZ,insideOnZ,off]. Contrasts for all-strata mixture vs top or uniform mixture and vs overwrite, majority, table on the same panel. Hidden counts only ranks 9 to 16 in first two worlds. Unseen by history and comparator, shared count then gains across worlds.",
    }, evaluate(m.read(9430), m.read(9431), m.read(9432))


if __name__ == "__main__":
    m.io.save(m.file(9433, "score"), *report())
