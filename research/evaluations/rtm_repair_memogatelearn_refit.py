"""R7978/R7984. Check conditional gate fits and held-out actions independently."""

import numpy as np
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoparallel_verify import _PROFILES
from rtm_repair_memorevise_verify import _vote
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparatelearn_verify import _features, _posterior


def _profile():
    return np.array(
        [
            0 if i > j + 1 else 2 if j > i + 1 else 1
            for i in range(13)
            for j in range(13)
        ]
    )


def _inputs(d, z, reader, profile):
    np.testing.assert_array_equal(d["profiles"], _PROFILES)
    margins = _values(z["margins"], (2, 3, 64, 2, 2, 2, 17))
    if reader < 2:
        values = np.take(margins[reader], [0, 14, 15], axis=-1)
    else:
        # R7948 has no ridge ablation columns. Recreate both masked
        # readers by summing the remaining individual and joint channels.
        key = _values(d["testKey"], (64, 2, 2, 2, 2, 3, 19))[..., 0, :, :]
        coef = _values(z["coef"], (171,)).reshape(3, 3, 19)
        profiles = np.column_stack((np.ones(3), 1 - 2 * _PROFILES))
        terms = np.einsum("...ck,rck,pr->p...c", key, coef, profiles)
        old, recent, joint = np.moveaxis(terms, -1, 0)
        np.testing.assert_allclose(
            margins[..., 8],
            np.stack([terms.sum(-1)] * 2),
            rtol=0,
            atol=1e-12,
            err_msg="ridge",
        )
        values = np.stack((margins[0, ..., 8], recent + joint, old + joint), -1)
    return _features(d, z, reader, profile), _vote(values)


def _refit(x, y, mass, coef):
    # Only cases included in this regression enter its normalization.
    if not len(y):
        np.testing.assert_array_equal(coef, 0, err_msg="empty fit")
        return
    w = mass / mass.sum()
    n = x.shape[-1]
    diff = x - x[-1]
    shift = w @ diff
    center = x[-1] + shift
    diff -= shift
    scale = np.sqrt(w @ (diff * diff))
    use = scale > 1e-12
    beta = coef[1 : n + 1]
    np.testing.assert_array_equal(coef[n + 1 :], 0, err_msg="unused slope")
    np.testing.assert_array_equal(beta[~use], 0, err_msg="constant slope")
    # Solve in standardized units with an explicit unpenalized intercept.
    design = np.column_stack((np.ones(len(x)), diff[:, use] / scale[use]))
    root = np.sqrt(w)
    rank = int(use.sum())
    penalty = np.column_stack((np.zeros(rank), 0.1 * np.eye(rank)))
    lhs = np.vstack((design * root[:, None], penalty))
    rhs = np.r_[y * root, np.zeros(rank)]
    solution = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    actual = np.r_[coef[0] + center @ beta, beta[use] * scale[use]]
    np.testing.assert_allclose(
        actual, solution, atol=1e-11, rtol=0, err_msg="gate coefficients"
    )


def verify_fit(dev, z, w, changed):
    weights = _values(w, (3, 3, 2, 14))
    profile = _profile()
    mass, posterior = _posterior()
    freq = np.empty((3, 2))
    prob = np.broadcast_to(mass[:, None, None], (169, 64, 2, 2, 2)).ravel()
    np.testing.assert_array_equal(z["vote"], _vote(z["margins"]))
    for reader in range(3):
        features, votes = _inputs(dev, z, reader, profile)
        design = features.reshape(-1, 13)
        for side in (0, 1):
            delta = (votes[..., side + 1] - votes[..., 0])[profile]
            # A tie changes the reward by a half, not by a full point.
            target = np.zeros_like(delta, dtype=float)
            for truth in (0, 1):
                target += posterior[:, None, None, ..., truth] * (0.5 - truth) * delta
            active = delta.ravel() != 0
            freq[reader, side] = prob[active].sum() / 128
            for variant, n in enumerate((13, 7)):
                _refit(
                    design[active, :n],
                    target.ravel()[active],
                    prob[active],
                    weights[reader, variant, side],
                )
            _refit(design, target.ravel(), prob, weights[reader, 2, side])
    np.testing.assert_allclose(
        _values(changed, (3, 2)), freq, atol=1e-12, rtol=0, err_msg="changed"
    )
    return freq


def _select(scores, votes):
    # Sort only the two effective gains. A near tie or nonpositive
    # maximum keeps both individual records.
    gain = np.where((votes[..., 1:] != votes[..., :1])[..., None, :], scores, 0.0)
    largest = gain.max(-1)
    unique = largest - gain.min(-1) > 1e-12
    return np.where(unique & (largest > 1e-12), 1 + gain.argmax(-1), 0).astype(np.int8)


def verify_actions(d, x, w, actions):
    weights = _values(w, (3, 3, 2, 14))
    np.testing.assert_array_equal(weights[:, 1, :, 8:], 0)
    profile = _profile()
    np.testing.assert_array_equal(x["profile"], profile, err_msg="profile")
    np.testing.assert_array_equal(x["rates"], np.asarray(_RATES) / 20, err_msg="rates")
    expected = np.empty((3, 169, 64, 2, 2, 2, 3), dtype=np.int8)
    for reader in range(3):
        features, votes = _inputs(d, x, reader, profile)
        cols = [0, 14, 15] if reader < 2 else [8, 11, 12]
        stored = x["vote"][reader] if reader < 2 else x["vote"][0]
        np.testing.assert_array_equal(
            votes, np.take(stored, cols, axis=-1), err_msg="mask votes"
        )
        coef = weights[reader].reshape(6, 14)
        scores = features @ coef[:, 1:].T + coef[:, 0]
        if not np.isfinite(scores).all():
            raise ValueError("Invalid predicted advantages")
        expected[reader] = _select(
            scores.reshape(*features.shape[:-1], 3, 2), votes[profile]
        )
    if np.asarray(actions).dtype != np.int8:
        raise ValueError("Invalid action dtype")
    np.testing.assert_array_equal(actions, expected, err_msg="actions")
    return expected
