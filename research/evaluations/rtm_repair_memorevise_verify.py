"""R7863. Replay either evidence order and check slot-specific corrections."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalc_verify import _individual, _support
from rtm_repair_memofactor_verify import _values
from rtm_repair_memopick_verify import _ridge


def _evidence(d):
    runs = np.asarray(d["runs"])
    if runs.shape != (64, 3, 3):
        raise ValueError("Expected two records and one query")
    # Enumerate expressions once in the original H,P order. Swapping
    # their time labels exchanges the two single-record channels. The
    # joint channel is indexed by P's implementation in either order.
    turn, h, b = np.indices((2, 2, 2))
    idx = (
        np.stack((h, b, np.where(turn, h, b)), axis=-1),
        np.stack((turn, 1 - turn, 2 + (h != b)), axis=-1),
    )
    counts = np.stack([_support(r)[idx] for r in runs]).swapaxes(4, 5)
    np.testing.assert_array_equal(d["support"], counts)
    old = np.stack([_individual(r)[idx] for r in runs])
    a, b = np.moveaxis(counts[..., 0, :, :, :], -1, 0)
    parts = np.stack(
        (
            (a - b) / np.maximum(1, a + b),
            np.log1p(a) - np.log1p(b),
            np.sign(a) - np.sign(b),
        ),
        axis=-1,
    )
    key = np.concatenate((old, parts.reshape(*old.shape[:-1], 9)), axis=-1)
    expected = np.stack((key, -key), axis=4)
    np.testing.assert_allclose(
        _values(d["testKey"], expected.shape), expected, rtol=0, atol=1e-12
    )
    return key, counts[..., 0, :, :, :]


def _controls(d):
    key, counts = _evidence(d)
    coef = _ridge(d)
    ridge = key.reshape(64, 2, 2, 2, 57) @ coef
    simple = key[..., 1:, :10] @ _values(d["coef"], (10,))
    for group in reversed(range(3)):
        supported = counts[..., 1:, group, :].any(-1)
        simple = np.where(supported, key[..., 1:, 10 + 3 * group], simple)
    return coef, np.concatenate((ridge[..., None], simple), axis=-1)


def _vote(margin):
    return np.where(abs(margin) > 1e-12, np.sign(margin), 0).astype(np.int8)


def _paired(logits):
    # Display order, method and answer are the three innermost axes.
    canonical = (logits[..., 0, :, :] + logits[..., 1, :, ::-1]) / 2
    return canonical[..., 0] - canonical[..., 1]


def _trace(r):
    raw = _values(r["logits"], (64, 2, 2, 2, 2, 12, 2))
    base = raw[..., 0, :]
    clean = np.stack((base[:, :, 0, 0], base[:, :, 1, 1]), axis=2)
    for key, expected in (
        ("live", base),
        ("restored", clean),
        ("restoredCheck", clean),
    ):
        shape = expected.shape if key == "live" else (512, 2)
        actual = _values(r[key], shape).reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.003, err_msg=key)
        np.testing.assert_array_equal(
            _vote(_paired(actual[..., None, :])),
            _vote(_paired(expected[..., None, :])),
            err_msg=key,
        )
    return _paired(raw)


def decisions(d, raw, z):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    coef, controls = _controls(d)
    margins = np.empty((2, 64, 2, 2, 2, 15))
    margins[..., 12:] = controls
    for i, r in enumerate(raw):
        margins[i, ..., :12] = _trace(r)
    votes = _vote(margins)
    expected = {"margins": margins, "vote": votes, "coef": coef}
    _check({k: z[k] for k in expected}, expected)
    return votes


def _regimes(votes):
    # Error counts in twentieths, conditional on the actual version.
    old = np.array([[20, 15, 18, 15], [0, 5, 2, 5]])
    new = np.array([[20, 18, 15, 15], [0, 2, 5, 5]])
    total = np.zeros((2, 64, 4, 15), np.int64)
    for h, b in np.ndindex(2, 2):
        difference = old[h] * new[b] - old[1 - h] * new[1 - b]
        total += votes[:, :, :, h, b].sum(2)[:, :, None, :] * difference[:, None]
    # Four tools, two time orders, two truths, four hundred error
    # tickets and two half-points for a correct answer.
    return 0.5 + total.reshape(2, 16, 4, 4, 15).sum(2) / 12800


def _corrections(runs, votes):
    distinguish = runs[:, :2, 1] != runs[:, :2, 2]
    clean = np.stack((1 + votes[:, :, :, 0, 0], 1 - votes[:, :, :, 1, 1]), axis=3)
    result = []
    for slot in range(2):
        # For either time order, the corrected record must actually change.
        eligible = distinguish[:, [slot, 1 - slot]]
        np.testing.assert_array_equal(eligible.reshape(16, 8).sum(1), 6)
        before = np.stack(
            (1 + votes[:, :, :, 1 - slot, slot], 1 - votes[:, :, :, slot, 1 - slot]),
            axis=3,
        )
        delta = clean - before
        # Compute gains and losses before averaging. A transition from a
        # tie to a correct answer contributes a single half-point of gain.
        points = np.stack(
            (before, clean, np.maximum(delta, 0), np.maximum(-delta, 0)), axis=-1
        )
        points *= eligible[None, :, :, None, None, None]
        grouped = points.reshape(2, 16, 4, 2, 2, 15, 4).sum((2, 3, 4))
        result.append(grouped / (6 * 2 * 2))
    return np.stack(result, axis=2)


def verify(d, raw, z, y):
    votes = decisions(d, raw, z)
    groups = _regimes(votes)
    result = {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "corrections": _corrections(d["runs"], votes),
    }
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memorevise_data as src

    sources = (7858, 7859, 7860, 7861, 7862)
    labels = ("data", "qwen", "gemma", "policy", "score")
    d, q, g, z, y = (
        src.io.load(src.file(n, label), src.PINS[n])
        for n, label in zip(sources, labels, strict=True)
    )
    result = verify(d, [q, g], z, y)
    metadata = {
        "run": 7863,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in sources],
        "layout": "Recreate both record orders, weighted regression and simple controls. Check live and both repaired outputs, integrate four error regimes and tally paired gains and losses for each corrected slot.",
    }
    if save:
        src.io.save(src.file(7863, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
