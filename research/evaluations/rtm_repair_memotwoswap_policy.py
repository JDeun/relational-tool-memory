"""R8413. Re-read exchanged events and calibrate permission out of family."""

import numpy as np
import rtm_repair_memotwoacct_data as old
import rtm_repair_memotwoacct_policy as prior
import rtm_repair_memotwoswap_data as data

ARMS = (
    "primary",
    "oldContext",
    "oldIndependent",
    "newSingleZero",
    "newBothZero",
    "newSingleCalibrated",
    "character",
    "newAgreement",
)


def calibrate(gram, y, fold):
    """Exact deleted-block ridge predictions without using held-out activations."""
    n = len(y)
    if gram.shape != (n, n) or fold.shape != (n,) or not np.isfinite(gram).all():
        raise ValueError("Unexpected calibration inputs")
    inv = np.linalg.inv(gram + 0.1 * np.eye(n))
    alpha = inv @ y
    deleted = np.empty_like(alpha)
    for f in np.unique(fold):
        rows = np.flatnonzero(fold == f)
        deleted[rows] = y[rows] - np.linalg.solve(inv[np.ix_(rows, rows)], alpha[rows])
    return alpha, deleted, max(0.0, float(deleted[y < 0].max()))


def features(previous, new):
    def join(k):
        return np.concatenate(
            [previous[k][:768], new[k][:384], previous[k][-120:], new[k][384:]]
        )

    return join("means"), join("last")


def combine(context, isolated, old_permission, new_permission, threshold, mirror, char):
    reverse = np.r_[mirror, np.arange(len(mirror), len(context))]
    addressed = np.arange(len(context)) < len(mirror)
    role = np.where(addressed, 0.5 * (context - context[reverse]), context)
    both = np.minimum(new_permission, new_permission[reverse])
    calibrated = both - threshold
    conflict = addressed & ((context >= 0) == (context[reverse] >= 0))
    output = [
        (role, calibrated),
        (context, old_permission),
        (isolated, old_permission),
        (context, new_permission),
        (role, both),
        (context, new_permission - threshold),
        (char[:, 0], char[:, 1]),
        (role, np.where(conflict, -1.0, calibrated)),
    ]
    return np.stack([np.column_stack(row) for row in output], axis=1)


def learn(previous, new, sign, labels, panel, char):
    # The older capture's evaluation rows never enter the fit or this test.
    means, last = features(previous, new)
    n = len(labels)
    regular = np.r_[0:768, n : len(last)]
    context = prior.bind(means[regular, :3], sign[:, 0])
    separated = np.concatenate(
        [previous["single"][previous["index"][:768]], new["single"][new["index"][384:]]]
    )
    isolated = prior.bind(separated, sign[:, 0])
    action = prior.unit(means[:, 3])
    end = prior.unit(last)
    kernel = 0.5 * (action @ action[:n].T + end @ end[:n].T)
    old_permission = prior.ridge(kernel[regular, :768], sign[:, 1])
    alpha, oof, th = calibrate(kernel[:n], labels, panel["fold"])
    new_permission = kernel[n:] @ alpha
    scores = combine(
        context, isolated, old_permission, new_permission, th, panel["mirror"], char
    )
    return scores, oof, th


def report():
    train = old.read(8398)
    panel = data.read(8410)
    sign = train["sign"].astype(float)
    full = np.concatenate(
        [
            train["train"],
            panel["extra"],
            train["ordinary"],
            panel["test"],
            panel["ordinary"],
        ]
    )
    # Ordinary control rows contribute no role. For the character reference,
    # use all added permission labels and only the original role examples.
    labels = np.r_[sign[:, 1], -np.ones(504)]
    events = np.concatenate([train["train"], panel["test"], panel["ordinary"]])
    char, _ = prior.literal(events, sign)
    bank, index = prior.gram(full[:, 3])
    kernel = bank[index[:, None], index[None, : len(labels)]]
    char[:, 1] = prior.ridge(kernel, labels)
    fits = [
        learn(old.read(8399 + i), data.read(8411 + i), sign, labels, panel, char)
        for i in range(2)
    ]
    score, cal, threshold = (np.stack(v) for v in zip(*fits, strict=True))
    if not np.isfinite(score).all() or not np.isfinite(cal).all():
        raise ValueError("Non-finite scores")
    named, account = prior.address(full[len(labels) :])
    if not named[:1152].all() or named[1152:].any():
        raise ValueError("Unexpected pair of addresses")
    first = score[..., 0] >= 0
    permit = score[..., 1] > 0
    route = np.where(
        named[None, :, None] & permit, account[None, :, None] ^ (~first), -1
    ).astype(np.int8)
    return {
        "run": 8413,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8398, 8399, 8400, 8410, 8411, 8412)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": "Held-out triples then 72 ordinary. Score for first event and effective permission margin before address check. Calibration by deleted training family, not test rows.",
    }, {
        "score": score,
        "cal": cal,
        "threshold": threshold,
        "first": first,
        "permit": permit,
        "route": route,
    }


if __name__ == "__main__":
    data.io.save(data.file(8413, "policy"), *report())
