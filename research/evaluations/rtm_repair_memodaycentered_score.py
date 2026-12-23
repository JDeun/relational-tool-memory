"""R8871. Compare fixed uncentered and cross-domain centered verdicts."""

import numpy as np
import rtm_repair_memodaycentered_data as data
import rtm_repair_memodaynotice_data as notice
from rtm_repair_memodayonestate_score import _codes

SEED = 887001
SHAPE = (2, 64, 8, 2, 4)


def _ordering(margins, reports):
    """Compare positive with negative reports only within one policy and source."""
    positive = reports.transpose(0, 2, 1).astype(bool)
    if not (positive.sum(-1) == 2).all():
        raise ValueError("Expected two positive and two negative reports per source")
    pairs = positive[..., :, None] & ~positive[..., None, :]
    a, b = margins[..., :, None], margins[..., None, :]
    twice = 2 * (a > b) + (a == b)
    return (twice * pairs[None, :, None]).sum((1, 4, 5)) / (2 * 64 * 4)


def _paired(correct):
    """Resample adjacent translations with fixed predictions and calibration."""
    groups = correct.reshape(2, 2, 32, 2, 8, 4).sum((3, 5))
    before, after = groups[:, 0], groups[:, 1]
    rivals = np.concatenate((before[..., 2:3], after[..., [0, 1, 3]]), axis=-1)
    diff = after[..., 2:3] - rivals
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    samples = diff[:, draws].sum(2) / 256
    ci = np.quantile(samples, (0.025, 0.975), axis=1)
    return diff.sum(1) / 256, np.moveaxis(ci, 0, -1)


def summarize(raw, adjusted, choice, truth):
    source = _codes(truth["source"], (64,), 2)
    choice = _codes(choice, (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    margins = raw["margins"]
    if (
        margins.shape != SHAPE
        or margins.dtype.kind != "f"
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Expected finite margins for each policy, method and source")
    ordering = _ordering(margins, reports)
    pred = np.stack([_codes(x["pred"], SHAPE, 2) for x in (raw, adjusted)], axis=1)
    np.testing.assert_array_equal(pred[:, 0], margins > 0)
    selected = np.where(
        choice[None, None, :, None, None], pred[..., 1, :], pred[..., 0, :]
    )
    correct = selected == target[None, None, :, None]
    follows = selected == reports[p, :, choice][None, None, :, None]
    hits = correct.sum((2, 4))
    delta, ci = _paired(correct)
    centered = hits[:, 1, 2]
    passed = (
        (centered >= hits[:, 0, 2] + 8)
        & (100 * centered >= 55 * 256)
        & (ci[:, 0, 0] > 0)
    )
    unique = (
        (centered[:, None] >= hits[:, 1, [0, 1, 3]] + 6) & (ci[:, 1:, 0] > 0)
    ).all(1)
    return {
        "hits": hits,
        "fidelity": follows.sum((2, 4)),
        "yes": selected.sum((2, 4)),
        "changed": (pred[..., 0, :] != pred[..., 1, :]).sum((2, 4)),
        "constant": (selected == selected[..., :1]).all(-1).sum(2),
        "ordering": ordering,
        "pairRate": ordering.mean(-1),
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
    }


def report():
    choice = notice.read(8854)["choice"]
    raw, adjusted = notice.read(8857), data.read(8870)
    return {
        "run": 8871,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8854, 8857, 8870)],
        "seed": SEED,
        "layout": (
            "Counts by model, raw/centered and R8857 method. Hits use the actual "
            "source. Fidelity, yes and constant use the selected source. Changed "
            "counts differing answers under A and B. Ordering scores raw margins "
            "within policy by model, method and source, with half credit for ties. "
            "Pair rate averages both sources. Differences compare centered internal "
            "with raw internal, centered direct, off and explicit. Paired intervals "
            "hold calibration and decisions fixed. Post hoc replay of R8853."
        ),
    }, summarize(raw, adjusted, choice, notice.labels())


if __name__ == "__main__":
    data.io.save(data.file(8871, "score"), *report())
