"""R7810. Fixed historical selectors with newly paired, executable tool operations."""

import numpy as np
import rtm_repair_memoeditmap_data as old
import rtm_repair_memoeditmap_feature as features
import rtm_repair_memofield_data as src
import rtm_repair_memointent_policy as previous
from rtm_repair_memointentmix_policy import COLUMNS

io, PINS = src.io, src.PINS
REG = "52c98c8857b544e1e0c1837d4d60826547ef77c5"
NEXT = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofieldcheck-{label}.json"


DEST = file(7810, "policy")


def fit(x):
    if x.shape != (256, 11) or not np.isfinite(x).all():
        raise ValueError("Expected prior 256 requests")
    scale = np.sqrt((x * x).mean(0))
    scale[scale == 0] = 1
    a = np.tanh(x / scale)
    weights = np.zeros((11, 3))
    for i, idx in enumerate(COLUMNS[:3]):
        h = a[:, idx]
        weights[list(idx), i] = np.linalg.solve(
            h.T @ h + 4 * np.eye(len(idx)), h.T @ np.tile([1.0, -1.0], 128)
        )
    return scale, weights


def route(prior, current):
    h = current["margins"]
    if h.shape != (2, 64, 2, 2, 11) or not np.isfinite(h).all():
        raise ValueError("Wrong query shape")
    scale, beta = map(
        np.stack, zip(*(fit(x.reshape(-1, 11)) for x in prior["margins"]), strict=True)
    )
    m = np.einsum("mijqk,mkr->mijqr", np.tanh(h / scale[:, None, None, None]), beta)
    left = abs(m[:, :, :, :, None])
    right = abs(m[:, NEXT, :, None])
    return {
        "vote": previous.sign(m),
        "margins": m,
        "order": np.sign(right - left).astype(np.int8),
        "scale": scale,
        "beta": beta,
    }


def transfer(record, query, coef):
    x, a, b = query
    choices = [features.signature(x, s) for s in (a, b)]
    # Each row is one possible old observation, not a label or a feature
    # derived from the other history. Candidate ordering is arbitrary.
    past = [features.signature(record[0], s) for s in record[1:]]

    def predict(pair):
        return np.asarray([features.difference(t, pair) @ coef for t in past])

    score = predict(choices)
    np.testing.assert_allclose(predict(choices[::-1]), -score, atol=1e-12, rtol=0)
    return score


def report():
    data = io.load(src.DEST, PINS[7804])
    prior = io.load(previous.DEST, PINS[7789])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7805)]
    decision = route(prior, previous.policy({"texts": data["texts"]}, raw))
    coef = io.load(old.DEST, PINS[7771])["coef"]
    runs = data["runs"]
    # These executions materialize the alternative replies of the selected
    # tool, once at each setting of its old input. Never query the new input.
    checked = np.asarray([src.execute(row[3], row[4]) for row in src.cases()])
    np.testing.assert_array_equal(checked, runs[:, 0])
    if (checked[:, 1] == checked[:, 2]).any():
        raise ValueError("Unidentifiable version")
    strength = np.stack([transfer(a, b, coef) for a, b in runs])
    return {
        "run": 7810,
        "registration": REG,
        "sources": [PINS[n] for n in (7771, 7789, 7804, 7805, 7806)],
        "layout": "Three frozen source selectors: positive and cosines, off and cosines, cosines. Check priority +1 left, -1 right, 0 equal. Output sign per tool and observed version, positive selects first candidate.",
    }, dict(
        **decision, checked=checked, strength=strength, output=previous.sign(strength)
    )


if __name__ == "__main__":
    io.save(DEST, *report())
