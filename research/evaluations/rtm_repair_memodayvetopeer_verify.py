"""R9006. Independently integrate unknown reliability and audit probe preference."""

from itertools import product
from math import comb

import numpy as np
import rtm_repair_memodayvetopeer_data as data
from rtm_repair_memodaypriority_verify import THRESHOLD, _votes

SHAPE = (3, 512, 64)


def _mixture(votes, actions, replies):
    """Normalize only after combining all 3 x 2 x 8 latent configurations."""
    weighted = np.zeros(votes.shape[:-1])
    evidence = np.zeros(votes.shape[:-2])
    for rate, slot in product((0.9, 0.7, 0.5), (0, 1)):
        prior = np.where(votes[..., slot], rate, 1 - rate)
        selected = np.take_along_axis(prior, actions, axis=-1)
        for errors in product((False, True), repeat=3):
            clean = replies ^ errors
            # Six of the 24 probe responses in a world are wrong. The three
            # distinct probes in this group pin exactly three source bits.
            noise = comb(21, 6 - sum(errors)) / comb(24, 6)
            likelihood = np.where(clean, selected, 1 - selected).prod(axis=-1)
            mass = likelihood * (noise / 6)
            conditional = prior.copy()
            np.put_along_axis(conditional, actions, clean, axis=-1)
            weighted += mass[..., None] * conditional
            evidence += mass
    if np.any(evidence <= 0):
        raise ValueError("Inconsistent probe evidence")
    return weighted / evidence[..., None]


def _observations(obs, lock):
    """Use the selected diagnostic replies and no evaluation source labels."""
    actions = obs["actions"]
    if (
        actions.shape != (512, 8, 3)
        or actions.dtype.kind not in "iu"
        or np.any(actions < 0)
        or np.any(actions >= 8)
        or np.any(np.diff(np.sort(actions, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Expected three distinct local queries")
    queried = np.zeros((512, 8, 8), dtype=bool)
    np.put_along_axis(queried, actions, True, axis=-1)
    np.testing.assert_array_equal(
        queried.reshape(512, 64), lock["asked"], strict=True, err_msg="asked"
    )
    votes = _votes(obs["history"], (3, 512, 64, 2, 3)).reshape(3, 512, 8, 8, 2)
    if np.any(votes[..., 0] == votes[..., 1]):
        raise ValueError("Expected conflicting historical sources")
    replies = _votes(obs["observed"], (3, 512, 8, 3, 3))
    for r in range(3):
        predicted = lock["prob"][r, :, 2].reshape(512, 8, 8) > THRESHOLD
        selected = np.take_along_axis(predicted, actions, axis=-1)
        np.testing.assert_array_equal(selected, replies[r], err_msg="probe choices")
        direct = _mixture(votes[r], actions, replies[r])
        np.testing.assert_allclose(
            direct.reshape(512, 64),
            lock["prob"][r, :, 4],
            atol=1e-12,
            rtol=0,
            err_msg="reliability mixture",
        )


def _paired(hits):
    draws = np.random.default_rng(900304).integers(512, size=(4096, 512))
    net = hits - hits[:, :, :1]
    ci = np.empty((3, 7, 2))
    for r, k in np.ndindex(3, 7):
        samples = np.sort(net[r, :, k][draws].sum(axis=1))
        for end, tail in enumerate((1, 39)):
            i, rem = divmod((len(samples) - 1) * tail, 40)
            ci[r, k, end] = ((40 - rem) * samples[i] + rem * samples[i + 1]) / (
                40 * 512
            )
    return net.sum(axis=1) / 512, ci


def check(lock, source, expected):
    p, asked = lock["prob"], lock["asked"]
    if (
        p.shape != (3, 512, 7, 64)
        or p.dtype != np.float64
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid probability panel")
    if (
        source.shape != SHAPE
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Invalid source labels")
    if (
        asked.shape != (512, 64)
        or asked.dtype.kind != "b"
        or not np.all(asked.reshape(512, 8, 8).sum(-1) == 3)
    ):
        raise ValueError("Invalid asked mask")
    truth = source[:, :, None, :]
    choice = p > THRESHOLD
    wrong = choice != truth
    hits = 64 - np.count_nonzero(wrong, axis=-1)
    observed = 24 - np.count_nonzero(wrong & asked[None, :, None, :], axis=-1)
    np.testing.assert_array_equal(observed[:, :, 2], 18, err_msg="observed hits")
    error = np.where(truth == 0, p, 1 - p)
    brier = np.square(error).sum(axis=(1, 3)) / (512 * 64)
    delta, ci = _paired(hits)
    stable = not np.any((choice[:, :, 2] != choice[:, :, 0]) & ~asked)
    passed = stable and all(delta[r, 2] >= 1 and ci[r, 2, 0] > 0 for r in (1, 2))
    checked = {
        "hits": hits.sum(axis=1) / 512,
        "observedHits": observed.sum(axis=1) / 512,
        "otherHits": (hits - observed).sum(axis=1) / 512,
        "brier": brier,
        "delta": delta,
        "ci": ci,
        "harm": brier > brier[:, 1:2],
        "passed": np.asarray(passed),
        "adopt": np.asarray(passed and delta[0, 2] > -1),
    }
    if expected.keys() != checked.keys():
        raise ValueError("Missing or unexpected R9005 field")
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
    obs, lock = data.read(9003), data.read(9004)
    _observations(obs, lock)
    checked = check(lock, data.labels(obs["seeds"]), data.read(9005))
    return {
        "run": 9006,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9003, 9004, 9005)],
        "layout": (
            "All three reliability conditions, 512 worlds each. Replayed probe "
            "locations, their choices and the reliability mixture before grading. "
            "Checked paired world effects and the loss limit at 90% reliability."
        ),
    }, {
        "reproduced": np.ones(3, dtype=bool),
        **{key: checked[key] for key in ("passed", "adopt")},
    }


if __name__ == "__main__":
    data.io.save(data.file(9006, "verify"), *report())
