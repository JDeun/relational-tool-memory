"""Remove explicit report differences at inference or refit the full map."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets
from rtm_repair_memodaydory_response import META as OLD
from rtm_repair_memodaydory_revert import bound

META = {
    "registration": "c85a0898242e099f7d92c5b70d0fe58bcdc4553b",
    "training": OLD["training"],
    "budget": OLD["budget"],
    "paths": ["directX", "directZ", "rtm"],
    "variants": ["F", "Z", "R", "F0", "Z0"],
    "trainingOnly": True,
}


def predict(raw, group, prior):
    b, h, j = (np.asarray(raw[k], float) for k in ("base", "norm", "pre"))
    d = j.shape[1]
    scores = np.full((3, 5, 64), np.nan)
    if (
        not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or (h <= 0).any()
        or not np.array_equal(group[::2], group[1::2])
    ):
        raise ValueError("Malformed groups or norm")
    for k in range(8):
        fit = group != k
        test = ~fit
        jac = j @ prior["basis"][k].T
        sigma = np.linalg.norm(jac[fit]) / np.sqrt(fit.sum())
        radius = 0.05 * sigma * h[test]
        for i, name in enumerate(("x", "z", "x")):
            f = raw[name].astype(float)
            reduced = np.column_stack([f[:, :d], f[:, -1]])
            g = jac[test] / sigma if i == 2 else np.ones((8, 1))
            coef = prior["coef"][k, i, :, :, : g.shape[1]]
            w = f[fit].T @ coef[0]
            z = np.vstack([w[:d], w[-1]])
            refit = reduced[fit].T @ coef[1]
            moves = (f[test] @ w, reduced[test] @ z, reduced[test] @ refit)
            for m, v in enumerate(moves):
                shift = (v * g).sum(1)
                if m < 2:
                    scores[i, 3 + m, test] = b[test] + shift
                ratio = radius / np.maximum(np.linalg.norm(v, axis=1), 1e-12)
                scores[i, m, test] = b[test] + shift * np.minimum(1, ratio)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite cross-fitted results")
    return scores


def summarize(scores, y, layout):
    """Group contrasts by context, then language. The positive source is first."""
    if (
        scores.shape != (3, 5, 64)
        or not np.isfinite(scores).all()
        or y.dtype != np.bool_
        or y.shape != (64,)
    ):
        raise ValueError("Expected complete paired binary data")
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    order = np.argsort(layout.ravel())
    target = y.reshape(32, 2)[order].reshape(8, 2, 2, 2)
    np.testing.assert_array_equal(target[:, :, 0], target[:, :, 1])
    conflict = target[..., 0] != target[..., 1]
    np.testing.assert_array_equal(conflict.sum(1), 1)
    s = scores.reshape(3, 5, 32, 2)[:, :, order].reshape(3, 5, 8, 2, 2, 2)
    hits = (s[:, :3] > 0) == target
    correct = hits.reshape(3, 3, 64)
    both = hits.all(-1)

    def oriented(mask):
        return (s[..., 0] - s[..., 1])[:, :, mask].reshape(3, 5, 8, 2)

    sign = np.where(target[..., 0][conflict].reshape(8, 2), 1.0, -1.0)
    con = oriented(conflict) * sign
    inv = oriented(~conflict) * sign
    did = con - inv
    terms = np.stack(
        [
            did[:, 3] - did[:, 4],
            (did[:, 0] - did[:, 3]) - (did[:, 1] - did[:, 4]),
            did[:, 1] - did[:, 2],
        ],
        axis=1,
    )
    total = did[:, 0] - did[:, 2]
    np.testing.assert_allclose(terms.sum(1), total, atol=1e-12, rtol=1e-12)

    def average(v):
        return v.mean(-1).mean(-1).tolist()

    choices = [bound(c[1], c[0], int(c[2].sum())) for c in correct]
    out = {
        "variants": ["F", "Z", "R"],
        "terms": ["explicit", "clipping", "refitting"],
        "hits": correct.sum(-1).tolist(),
        "conflictBoth": both[:, :, conflict].sum(-1).tolist(),
        "invariantBoth": both[:, :, ~conflict].sum(-1).tolist(),
        "signedConflict": average(con[:, :3]),
        "absoluteInvariant": average(abs(inv[:, :3])),
        "signedTerms": average(terms),
        "absoluteTerms": average(abs(terms)),
        "totalSigned": average(total),
        "bySituation": terms.mean(-1).tolist(),
        "oracleWidths": [1, 2, 4, 8],
        "oracle": [r["upper"] for r in choices],
    }
    # Independent row enumeration, reusing neither masks nor the reshape order.
    loc = {int(case): 2 * idx for idx, case in enumerate(layout.ravel())}
    for context in range(8):
        for lang in range(2):
            first, second = (loc[4 * context + 2 * q + lang] for q in (0, 1))
            if y[first] == y[first + 1]:
                first, second = second, first
            positive = int(not y[first])
            negative = 1 - positive
            diff = scores[:, :, first + positive] - scores[:, :, first + negative]
            fixed = scores[:, :, second + positive] - scores[:, :, second + negative]
            np.testing.assert_allclose(con[:, :, context, lang], diff, atol=1e-12)
            np.testing.assert_allclose(inv[:, :, context, lang], fixed, atol=1e-12)
    return out


def run(command, folder, digest=None):
    raw = io.load(folder / "train.json", META["training"])
    prior = io.load(folder / "budget.json", META["budget"])
    layout = design(TRAIN)[1]
    group = np.repeat(layout.ravel() // 4, 2)
    path = folder / "refit.json"
    if command == "freeze":
        scores = predict(raw, group, {k: prior[k] for k in ("coef", "basis")})
        io.save(path, META, {"scores": scores})
        return
    if command != "verify" or not digest:
        raise ValueError("Need a sealed archive")
    from rtm_repair_memodaydory_refitcheck import cancellation, verify

    scores = io.load(path, digest)["scores"]
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Wrong experiment")
    audit = verify(raw, group, prior, scores)
    if not audit["reproduced"]:
        raise ArithmeticError("Unable to verify scores")
    audit.update(cancellation(raw, layout, prior, scores))
    return {
        "seal": digest,
        "audit": audit,
        "result": summarize(scores, targets(TRAIN)[0].ravel(), layout),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    output = run(a.command, a.folder, a.seal)
    if output is not None:
        print(json.dumps(output, sort_keys=True, allow_nan=False))
