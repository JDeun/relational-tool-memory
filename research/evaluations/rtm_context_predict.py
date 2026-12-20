"""Balanced context predictors. Only the sixteen development tool labels enter training."""

from collections import Counter

import numpy as np
import rtm_context_binding as binding
import rtm_context_policy as policy

ARMS = binding.ARMS + (
    "baseLogits",
    "jointLogits",
    "cosine",
    "trigram",
    "neutral",
    "old",
    "outer",
    "outerPlus",
)
BASE_COUNT = 16
DEV = 64
Y = np.tile([True, True, False, False], 16)


def grouped(x, perm):
    if len(x) != 224 or not np.array_equal(np.sort(perm), np.arange(224)):
        raise ValueError("Expected two independent presentations per question")
    return x[np.argsort(perm)].reshape(112, 2, *x.shape[1:])


def outer_score(kernel, y):
    # Index orientation only for development rows used in a fit.
    if kernel.shape != (224, 224) or y.shape != (DEV,):
        raise ValueError("Invalid Gram matrix or developer labels")
    target = ((2 * y.astype(float) - 1)[:, None] * [1.0, -1.0]).reshape(-1)
    idx = np.arange(224)
    scores = np.empty(224)
    for group in range(17):
        eval_rows = idx // 8 == group if group < 16 else idx >= 128
        train = (idx < 128) & ~eval_rows
        gram = kernel[train][:, train]
        coef = np.linalg.solve(gram + np.eye(len(gram)), target[train[:128]])
        scores[eval_rows] = kernel[eval_rows][:, train] @ coef
    return scores.reshape(112, 2)


def gram(z):
    z = policy.unit(z)
    return z @ z.T


def outer(e, r, h, perm, y=Y):
    g = gram(e) * gram(r)
    full = gram(h)
    order = np.argsort(perm)
    return [outer_score(k[order][:, order], y) for k in (g, (g + full) / 2)]


def trigram(records):
    def counts(row):
        value = str(row).removeprefix("Text: ").removesuffix("\nMeaning:").lower()
        return Counter(value[i : i + 3] for i in range(len(value) - 2))

    rows = [counts(v) for v in records]
    vocab = sorted(set().union(*rows))
    return np.array([[r[k] for k in vocab] for r in rows], float)


def similarity(records, ids):
    q, a, b = ids.T
    v = policy.unit(records)
    return (v[q] * (v[a] - v[b])).sum(-1)


def infer(text, read, write, perm, damaged=False):
    ids = text["ids"].copy()
    h, logits = write["h"], write["logits"]
    expected_r = write["r"].copy()
    if damaged:
        held = perm >= 2 * DEV
        ids[held, 1:] = ids[held, 1:][:, ::-1].copy()
        h, logits = h.copy(), logits.copy()
        h[:, held] = write["badH"][:, held]
        logits[:, held] = write["badLogits"][:, held]
        expected_r[held] *= -1
    e, r = binding.writes(
        read["mlpInput"], read["record_mlpInput"], ids, text["devNotes"]
    )
    np.testing.assert_allclose(r, expected_r, rtol=0, atol=1e-10)
    np.testing.assert_allclose(e, write["e"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(logits[0], read["logits"], rtol=0, atol=0.001)
    vectors = binding.features(h, e, r)
    base = [policy.cross_predict(grouped(v, perm), Y) for v in vectors]
    direct = [
        read["logits"][:, 0] - read["logits"][:, 1],
        logits[1, :, 0] - logits[1, :, 1],
        similarity(read["record_mlpInput"], ids),
        similarity(trigram(text["records"]), ids),
        np.zeros(len(ids)),
        np.zeros(len(ids)),
    ]
    return np.stack(
        [*base, *(grouped(v, perm) for v in direct), *outer(e, r, h[0], perm)]
    )


def prepare(scores, scales=None):
    if scores.shape != (len(ARMS), 112, 2) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    if scales is None:
        scales, loss = map(
            np.stack, zip(*(policy.calibrate(v[:DEV], Y) for v in scores), strict=True)
        )
    else:
        loss = None
    p = policy.sigmoid(scales[:, None] * policy.balanced(scores[:, DEV:]))
    p[ARMS.index("old")] = 1
    return {"scale": scales, "cv": loss, "prob": p, "pay": policy.purchase(p)}
