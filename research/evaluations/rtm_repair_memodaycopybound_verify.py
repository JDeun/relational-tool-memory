"""R9473. Recompute risk, chosen posterior and time from the raw trace."""

from functools import lru_cache

import numpy as np
import rtm_repair_memodaycopybound_theory as m
from rtm_repair_memodaycopybound_audit import check_theory
from rtm_repair_memodaycopyprior_audit import _masses, audit

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@lru_cache(maxsize=4096)
def adjusted(words, d, step):
    low = 1897**d * 6295 ** (32 - d)
    high = 271**d * 7921 ** (32 - d)
    x = (64 + step) * low + (64 - step) * high
    y = (64 - step) * low + (64 + step) * high
    z = [
        x * a + y * b for a, b in zip(_masses(words, 1), _masses(words, 7), strict=True)
    ]
    return np.array([v / z[0] for v in z[1:]])


def check(theory, bank, raw, policy, s):
    check_theory(theory)
    step = int(theory["step"])
    # Reuse the frozen independent transcript replay on two disjoint blocks.
    for a in (0, 512):

        def part(data, a=a):
            return {
                k: v[a : a + 512] if v.ndim and len(v) == 1024 else v
                for k, v in data.items()
            }

        audit(part(bank), part(raw))
    eq(raw["candidateProb"][:, :, :, :2], raw["candidateProb"][:, :, :, 2:])
    eq(np.unpackbits(policy["decision"], axis=-1), raw["candidateProb"] > 0.5)
    truth = (bank["truth"] != bank["old"][:, None])[:, None, :, None, :]
    d = (bank["history"][..., 0] != bank["history"][..., 1]).sum(-1)
    expected = np.empty_like(raw["candidateProb"][:, :, :, :2])
    for idx in np.ndindex(1024, 5, 2, 2):
        i = idx[0]
        words = [""] * 32
        for j, r in zip(raw["site"][idx], raw["reply"][idx], strict=True):
            words[j] += "1" if r != bank["old"][i, j] else "0"
        rank = bank["order"][i, :8]
        value = adjusted(tuple(words[j] for j in rank), int(d[i]), step)
        expected[idx].fill(value[-1])
        expected[idx][rank] = value[:8]
    close(expected, raw["candidateProb"][:, :, :, :2])
    eq(expected > 0.5, raw["candidateProb"][:, :, :, :2] > 0.5)
    p = np.concatenate((raw["prob"][:, :, :, 1], expected[:, :, :, 1, None]), axis=-2)
    loss = np.mean((truth - p) ** 2, axis=4).mean(2)
    correct = np.sum(truth == (p > 0.5), axis=4).mean(2)
    close(s["loss"], loss)
    eq(s["correct"], correct)
    weighted = (3 * loss[:, 0] + loss[:, 1]) / 4
    close(s["main"], weighted.mean(0))
    eq(s["acc"], (3 * correct[:, 0] + correct[:, 1]).mean(0) / 4)
    diff = weighted - weighted[:, 5:6]
    close(s["gain"], diff.mean(0))
    ids = np.random.default_rng(947201).integers(1024, size=(4096, 1024))
    for a in range(6):
        close(s["bounds"][a], np.percentile(diff[:, a][ids].mean(1), [2.5, 97.5]))
    ok = all(
        s["gain"][k] >= 0.0001
        and s["bounds"][k, 0] > 0
        and s["acc"][5] + 0.1 >= s["acc"][k]
        for k in (2, 3)
    )
    assert s["restored"]
    eq(s["primary"], ok)
    extra = loss.mean(0)[2:]
    close(s["excess"], extra[:, 5] - extra[:, 2])
    eq(s["transfer"], ok and max(s["excess"]) <= 0.001)
    eq(
        s["replace"],
        s["transfer"]
        and s["main"][5] <= s["main"][4] + 0.0001
        and extra[1, 5] < extra[1, 4],
    )
    for k, key in enumerate(("ns", "decodeNs", "candidateNs")):
        x = raw[key][:, :, :, 1].reshape(-1, 2) / 1e3
        assert x.min() > 0
        close(
            s["cost"][k],
            [
                x[:, 0].mean(),
                x[:, 1].mean(),
                np.median(x[:, 0]),
                np.percentile(x[:, 0], 95),
            ],
        )


def report():
    s = m.read(9472)
    check(m.read(9468), m.read(9469), m.read(9470), m.read(9471), s)
    return {
        "run": 9473,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in range(9468, 9473)],
        "layout": "Conditional copy counts, exact transcript masses and a separate replay of expected and observed resource and Brier gates.",
    }, {
        "reproduced": np.asarray(True),
        **{k: s[k] for k in ("primary", "transfer", "replace")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9473, "verify"), *report())
