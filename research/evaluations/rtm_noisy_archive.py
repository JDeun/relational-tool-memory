"""R5909. Keep frozen clean purchase plans separate from the outcome archives."""

import numpy as np
import rtm_identifier_policy as policy
import rtm_identifier_verify as identifier
import rtm_prefix_locks as locks
import rtm_prefix_score as prefix
import rtm_retrieval_score as retrieval

io = identifier.io
first = identifier.fixed
_PLANS = (
    (first.frozen.DEST, first.LOCK),
    (prefix.plan.DEST, locks.PINS[5873]),
    (retrieval.frozen.DEST, locks.PINS[5890]),
)
_SCORES = (
    (first.DEST, identifier.SOURCE),
    (prefix.DEST, locks.PINS[5874]),
    (retrieval.DEST, locks.PINS[5891]),
)
# R5873 keeps 32 single-display draws in separate rows after the first five.
_WIDTHS = (len(first.pred.ARMS), 37, len(retrieval.frozen.ARMS))
_ARMS = tuple(
    (names.index("direct"), names.index(internal))
    for names, internal in (
        (first.pred.ARMS, "rtm"),
        (prefix.plan.ARMS, "attention"),
        (retrieval.frozen.ARMS, "internal"),
    )
)


def _select(i, v):
    shape = (2, _WIDTHS[i], 2, 48)
    prob, mask = v["prob"], v["mask"]
    if (
        prob.shape != shape
        or prob.dtype.kind != "f"
        or mask.shape != (shape if i == 0 else (2, 2, *shape[1:]))
        or mask.dtype != bool
    ):
        raise ValueError("Unexpected archived forecast or purchase axes")
    p = np.take(prob, _ARMS[i], axis=1)
    m = np.take(mask if i == 0 else mask[:, 0], _ARMS[i], axis=1)
    if (
        not np.array_equal(1 - p[:, :, 0], p[:, :, 1])
        or not np.array_equal(m[:, :, 0], m[:, :, 1])
        or not np.array_equal(m, policy.plan(p)["mask"])
    ):
        raise ValueError("Incorrect mapping symmetry or clean purchase policy")
    return p, m


def predictions():
    """Load only the three pinned plans. Axes are suite, model, arm, direction, item."""
    rows = [_select(i, io.load(*source)) for i, source in enumerate(_PLANS)]
    return {
        k: np.stack(parts)
        for k, parts in zip(("prob", "mask"), zip(*rows), strict=True)
    }


def _names():
    data = (first.frozen.data, prefix.plan.data, retrieval.frozen.data)
    return np.array([d.native.NAMES for d in data])


def _own(i, raw):
    # R5857 stores benefit,uncertain before model. R5874 and R5891 store
    # own,common after model. Only each arm's own benefit schedule is valid.
    if raw.shape[:3] != (2, 2, _WIDTHS[i]):
        raise ValueError("Unexpected archived score axes")
    return np.take(raw[0] if i == 0 else raw[:, 0], _ARMS[i], axis=1)


def _outcomes(i, v, p, m, names):
    truth, response = v["truth"], v["reply"]
    if (
        truth.shape != (2, 2, 48)
        or truth.dtype != np.uint8
        or not np.isin(truth, [0, 1]).all()
        or not np.array_equal(truth[0], 1 - truth[1])
        or not np.array_equal(truth[:, 0], 1 - truth[:, 1])
        or response.shape != (4 * _WIDTHS[i], 2, 2, 48)
        or response.dtype != np.uint8
    ):
        raise ValueError("Unexpected target or check branches")
    replies = _own(i, response.reshape(2, 2, _WIDTHS[i], 2, 2, 48))
    if not np.array_equal(replies, np.where(m[..., None, :], np.arange(2)[:, None], 2)):
        raise ValueError("Missing, incorrect or unpurchased clean reply")

    # Confirm the tool order, branch codes and labels against the execution log.
    targets = v["targets"]
    if (
        targets.shape != (truth.size, len(first.trial.TARGET_COLUMNS))
        or targets.dtype.kind != "U"
        or not np.array_equal(
            targets[:, :3].astype(int), np.indices(truth.shape).reshape(3, -1).T
        )
        or not np.array_equal(targets[:, 3], np.tile(np.repeat(names, 4), 4))
        or not np.array_equal(targets[:, -1].astype(int), truth.ravel())
    ):
        raise ValueError("Target log does not match tool blocks or branch outcomes")

    keys = ("preRisk", "postRisk") if i == 1 else ("before", "post")
    before, post = (_own(i, v[key]) for key in keys)
    error = (p - truth[:, 0]) ** 2
    prior = 0.1875 + 0.25 * error
    for saved, items in ((before, prior), (post, np.where(m, error + 0.04, prior))):
        if (
            saved.shape != (2, 2)
            or saved.dtype.kind != "f"
            or not np.allclose(saved, items.mean(axis=(-1, -2)), atol=1e-12, rtol=0)
        ):
            raise ValueError("Archived clean cost differs from independent replay")
    return replies, truth, before, post


def observations():
    """After the noisy policy lock, recover purchased clean replies and paired costs."""
    frozen = predictions()
    names = _names()
    if names.shape != (3, 12) or names.dtype.kind != "U" or np.unique(names).size != 36:
        raise ValueError("Expected exactly 36 distinct tool names")
    rows = [
        _outcomes(i, io.load(*src), frozen["prob"][i], frozen["mask"][i], names[i])
        for i, src in enumerate(_SCORES)
    ]
    keys = ("reply", "truth", "before", "post")
    return {
        "names": names,
        **{k: np.stack(parts) for k, parts in zip(keys, zip(*rows), strict=True)},
    }
