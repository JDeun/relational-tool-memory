"""R9002. Audit the priority experiment without source labels in either baseline."""

from itertools import product
from math import comb

import numpy as np
import rtm_repair_memodaypriority_data as data

SHAPE = (3, 256, 64)
THRESHOLD = 0.5 + 1e-12


def _votes(rows, shape):
    if (
        rows.shape != shape
        or rows.dtype.kind not in "iu"
        or (rows < 0).any()
        or (rows > 7).any()
    ):
        raise ValueError("Invalid offer records")
    a, b, reply = np.moveaxis(rows, -1, 0)
    if np.any((a == b) | ((reply != a) & (reply != b))):
        raise ValueError("Invalid offer or observed reply")
    return reply == b


def _posterior(history, actions, replies, rate):
    """Marginalize the preferred slot and the eight possible three-probe errors."""
    weighted = np.zeros(history.shape[:-1])
    evidence = np.zeros(history.shape[:-2])
    for slot in (0, 1):
        prior = np.where(history[..., slot], rate, 1 - rate)
        selected = np.take_along_axis(prior, actions, axis=-1)
        for errors in product((False, True), repeat=3):
            # This is the probability of this particular pattern of errors.
            pattern = comb(21, 6 - sum(errors)) / comb(24, 6)
            clean = replies ^ errors
            likelihood = np.where(clean, selected, 1 - selected).prod(axis=-1)
            mass = 0.5 * pattern * likelihood
            conditional = prior.copy()
            np.put_along_axis(conditional, actions, clean, axis=-1)
            weighted += mass[..., None] * conditional
            evidence += mass
    if np.any(evidence <= 0):
        raise ValueError("Impossible observation")
    return weighted / evidence[..., None]


def _references(history, actions, observed, prob):
    """Check all groups using only history, probe locations and reported replies."""
    votes = _votes(history, (3, 256, 64, 2, 3)).reshape(3, 256, 8, 8, 2)
    replies = _votes(observed, (3, 256, 8, 3, 3))
    if np.any(votes[..., 0] == votes[..., 1]):
        raise ValueError("Historical receipts must conflict")
    if (
        actions.shape != (256, 8, 3)
        or actions.dtype.kind not in "iu"
        or (actions < 0).any()
        or (actions > 7).any()
        or np.any(np.diff(np.sort(actions, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Expected three distinct local probe indices")
    for regime, reliability in enumerate((0.9, 0.7, 0.5)):
        for arm, rate in ((3, 0.9), (4, reliability)):
            verified = _posterior(votes[regime], actions, replies[regime], rate)
            np.testing.assert_allclose(
                prob[regime, :, arm],
                verified.reshape(256, 64),
                rtol=0,
                atol=1e-12,
                err_msg=f"Direct arm {arm}, regime {regime}",
            )


def _effects(hits):
    draws = np.random.default_rng(899807).integers(256, size=(4096, 256))
    differences = hits[:, :, 1:2] - hits
    ci = np.empty((3, 5, 2))
    for r, k in np.ndindex(3, 5):
        totals = np.sort(differences[r, :, k][draws].sum(axis=1))
        for end, tail in enumerate((1, 39)):
            i, frac = divmod((len(draws) - 1) * tail, 40)
            ci[r, k, end] = ((40 - frac) * totals[i] + frac * totals[i + 1]) / (
                40 * 256
            )
    return differences.sum(axis=1) / 256, ci


def check(lock, source, expected):
    if (
        source.shape != SHAPE
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Expected binary source labels")
    for key, shape in (
        ("prob", (3, 256, 5, 64)),
        ("progress", (4, *SHAPE)),
        ("counter", SHAPE),
    ):
        x = lock[key]
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x > 1).any()
        ):
            raise ValueError(f"Invalid {key} probability panel")
    prob = lock["prob"]
    choice = prob > THRESHOLD
    truth = source[:, :, None, :]
    hits = 64 - np.count_nonzero(choice != truth, axis=3)
    delta, ci = _effects(hits)
    residual = np.where(truth == 0, prob, 1.0 - prob)
    brier = (residual * residual).sum(axis=(1, 3)) / (256 * 64)
    errors = np.count_nonzero((lock["progress"] > THRESHOLD) != source, axis=(2, 3))
    changed = np.count_nonzero(
        (lock["counter"] > THRESHOLD) != choice[:, :, 1], axis=(1, 2)
    )
    wins = (delta >= 1) & (ci[..., 0] > 0)
    passed = wins[:, 0] & wins[:, 2]
    strong = passed.copy()
    for k in (3, 4):
        strong &= wins[:, k] & (brier[:, 1] < brier[:, k])
    checked = {
        "meanHits": hits.sum(axis=1) / 256,
        "brier": brier,
        "delta": delta,
        "ci": ci,
        "progressHits": 64 - errors / 256,
        "changed": changed,
        "passed": passed,
        "strong": strong,
        "harm": brier[:, 1] > brier[:, 0],
    }
    if expected.keys() != checked.keys():
        raise ValueError("Missing or unknown R9001 field")
    for key, value in checked.items():
        np.testing.assert_equal(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(
                expected[key], value, strict=True, err_msg=key
            )
    return checked


def report():
    obs, lock = map(data.read, (8998, 9000))
    held_out = {k for k in obs if not k.startswith("train_")}
    if held_out != {"seeds", "history", "actions", "observed"}:
        raise ValueError("Unexpected held-out inputs")
    if "train_seeds" in obs and np.intersect1d(obs["train_seeds"], obs["seeds"]).size:
        raise ValueError("Training/evaluation overlap")
    _references(obs["history"], obs["actions"], obs["observed"], lock["prob"])
    np.testing.assert_array_equal(lock["progress"][0], 0.5)
    np.testing.assert_array_equal(lock["progress"][-1], lock["prob"][:, :, 1])
    checked = check(lock, data.labels(obs["seeds"]), data.read(9001))
    return {
        "run": 9002,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8998, 9000, 9001)],
        "layout": (
            "Reliabilities 0.9, 0.7, 0.5. Both analytic predictions are replayed "
            "over two latent priorities and eight error patterns per group before "
            "loading labels. World-level resampling checks all five comparisons."
        ),
    }, {
        "reproduced": np.ones(3, dtype=bool),
        **{k: checked[k] for k in ("passed", "strong", "harm")},
    }


if __name__ == "__main__":
    data.io.save(data.file(9002, "verify"), *report())
