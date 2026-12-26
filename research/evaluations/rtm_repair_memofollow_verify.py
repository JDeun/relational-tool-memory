"""R8172. Independent coefficient fits, direct voting and paired score audit."""

import numpy as np
import rtm_repair_memofollow_data as p
from rtm_repair_memofollow_check import check
from rtm_repair_memofollow_replay import replay, validate

io, PINS = p.io, p.PINS
DEST = p.file(8172, "verify")


def signed(bits):
    a, b, c, d, q = np.moveaxis(bits, 2, 0)
    main = np.where(a == b, -1, 1)
    other = np.where(c == d, -1, 1)
    return np.stack((np.where(q, 1, -1), main, other, main * other), -1)


def direct_scores(d, emb, coeff):
    states = signed(d["bits"])
    values = ((2.0 * d["train"] - 1)[..., None] * states[:128]).mean(1)

    def norm(a):
        den = np.linalg.norm(a, axis=1, keepdims=True)
        return a / np.where(den > 0, den, 1)

    x = norm(emb.astype(np.float64))
    means = [coeff[128:]]
    for center in (True, False):
        vec = norm(x - x[:128].mean(0)) if center else x
        g = vec @ vec.T
        s = g[128:, :128]
        sort = np.sort(s, axis=1)
        for k in (1, 5):
            gap = s - sort[:, [-k]]
            ties = np.abs(gap) <= 1e-12
            above = gap > 1e-12
            w = above + ties * ((k - above.sum(1)) / ties.sum(1))[:, None]
            means.append(w @ values / k)

        def fit(kernel, penalty, g_size=128):
            transfer = np.linalg.solve(
                kernel[:g_size, :g_size] + np.eye(g_size) * penalty,
                kernel[:g_size, g_size:],
            ).T
            return transfer @ values

        means.append(fit(g, 0.1))
        if center:
            means.append(fit(g, 1.0))
        for gamma in (1, 4, 16) if center else (4,):
            means.append(fit(np.exp(gamma * (g - 1)), 0.1))
    return np.einsum("ijk,ikl->ijl", states[128:], np.stack(means, -1))


def report():
    d = io.load(p.DEST, PINS[8167])
    y = io.load(p.file(8170, "policy"), PINS[8170])
    z = io.load(p.file(8171, "score"), PINS[8171])
    t = validate(d)
    eq = np.testing.assert_array_equal
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8168 + j, name), PINS[8168 + j])
        eq(x["bits"], d["bits"])
        coeff = replay(x["emb"], d["bits"], d["train"])
        np.testing.assert_allclose(coeff, x["coeff"], atol=1e-11, rtol=0)
        margin = direct_scores(d, x["emb"], coeff)
        np.testing.assert_allclose(margin, y["margins"][j, ..., 8:], atol=1e-11, rtol=0)
        eq(y["actions"][j, ..., 8:], margin > 1e-12)
        logits = x["logits"]
        eq(y["actions"][j, ..., :8], logits.argmax(-1))
        eq(y["margins"][j, ..., :8], np.diff(logits.astype(float), axis=-1)[..., 0])
        eq(y["restored"][j], (logits[:, :, 0] == logits[:, :, 7]).all())
        eq(y["general"][j], (x["generalMax"] == 0).all())
    return {
        "run": 8172,
        "registration": p.REG,
        "sources": [PINS[i] for i in range(8167, 8172)],
        "layout": "Recompute all training exclusions, direct scores in a four-predicate basis, neural actions, diagnostics, family resampling and gates.",
    }, check(
        y["actions"],
        t,
        d["group"][128:],
        d["kind"][128:],
        y["restored"],
        y["general"],
        z,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
