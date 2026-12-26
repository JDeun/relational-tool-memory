"""R9549. Check every open prediction and enumerate per-event gate advantages."""

import numpy as np
import rtm_repair_memodayearlygate_data as early
import rtm_repair_memodaytailgate_fit as gate
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywordshift_data as words
from rtm_repair_memodayearlygate_verify import capture, reconstruct
from rtm_repair_memodayearlygate_verify import replay as replay_early
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaywordshift_verify import replay as replay_words

eq = np.testing.assert_array_equal


def open_signs(scores):
    """R9525's arm 7 is already open. Arm 6 still needs midpoint subtraction."""
    delta = scores[6] - scores[6, 4]
    direct = np.where(delta == 0, scores[2], delta)
    result = np.stack([scores[7], direct]) > 0
    eq(result[0, 4], scores[2, 4] > 0)
    eq(result[1, 4], scores[2, 4] > 0)
    return result


def ticks(old, probability):
    eq(probability.shape, (len(old), 2, 2, 32))
    if (
        not np.isin(old, (-1, 1)).all()
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ValueError("Invalid past direction or posterior")
    strength = 4 * old[:, None, None, :] * (1 - 2 * probability)
    return np.rint(4 + strength).astype(int)


def enumerate_pairs(opened, facts, truth, tick):
    """Enumerate sites and both histories directly, with no per-tick weighting."""
    eq(opened.shape, (2, 9, 16, 16))
    eq(opened.dtype, np.bool_)
    eq(facts.shape, (16, 16, 2))
    eq(truth.shape, (len(tick), 2, 32))
    eq(tick.shape, (len(tick), 2, 2, 32))
    if not np.isin(truth, (-1, 1)).all() or not np.isin(tick, np.arange(9)).all():
        raise ValueError("Bad twin direction or trust level")
    counts = np.zeros((2, 2), np.int64)
    for site in range(32):
        context = site % 16
        side = (truth[:, :, site] < 0).astype(int)
        answer = facts[context].T[side]
        for shared in (0, 1):
            draws = tick[:, shared, :, site]
            internal, direct = opened[:, :, context][:, draws] == answer
            counts[0, shared] += np.count_nonzero(internal & ~direct)
            counts[1, shared] += np.count_nonzero(direct & ~internal)
    return counts


def report():
    import rtm_repair_memodaybinarycap_paths as m

    opened = m.read(9547)["opened"]
    eq(opened.shape, (2, 2, 2, 9, 16, 16))
    eq(opened.dtype, np.bool_)
    reader, detector = pair.read(9486), gate.read(9497)
    wins = np.empty((2, 2, 2), np.int64)
    losses = np.empty_like(wins)
    for j, (panel, start, first, replay) in enumerate(
        ((early, 9518, 9521, replay_early), (words, 9540, 9542, replay_words))
    ):
        facts = _labels(panel.read(start)["index"], start * 100 + 1).reshape(16, 16, 2)
        bank = panel.read(start + 1)
        replay(bank)
        tick = ticks(bank["old"], bank["prob"][:, :, :, 1, 4])
        for i, width in enumerate((1024, 1536)):
            raw = panel.read(first + i)
            if not capture(raw, width):
                raise AssertionError("Invalid model controls")
            scores, _, _ = reconstruct(raw, heads(reader, i), heads(detector, i))
            routes = open_signs(scores)
            eq(opened[j, i], routes)
            wins[j, i], losses[j, i] = enumerate_pairs(
                routes, facts, bank["truth"], tick
            )
    recorded = m.read(9548)
    for name, value in (
        (
            "disagree",
            np.count_nonzero(opened[:, :, 0] != opened[:, :, 1], axis=(-2, -1)),
        ),
        ("wins", wins),
        ("losses", losses),
        ("upper", wins / 1024),
        ("excluded", wins < 8192),
    ):
        eq(recorded[name].shape, value.shape)
        eq(recorded[name].dtype.kind, value.dtype.kind)
        eq(recorded[name], value)
    return {
        "run": 9549,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (
                9329,
                9486,
                9497,
                9518,
                9519,
                9521,
                9522,
                9540,
                9541,
                9542,
                9543,
                9547,
                9548,
            )
        ],
        "layout": "Independent open-path signs, SQL posterior replay and per-event binary oracle bounds by panel, backbone and error regime.",
    }, {
        "reproduced": np.asarray(True),
        "upper": wins / 1024,
        "excluded": wins < 8192,
    }


if __name__ == "__main__":
    import rtm_repair_memodaybinarycap_paths as m

    m.io.save(m.file(9549, "verify"), *report())
