"""R9467. Reconstruct action traces and inference with integer likelihoods."""

import numpy as np
import rtm_repair_memodaycopyprior_data as m
from rtm_repair_memodaycopyprior_audit import _masses, audit

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def check(bank, raw, policy, s):
    audit(bank, raw)
    eq(np.unpackbits(policy["decision"], axis=-1), raw["prob"] > 0.5)
    d = (bank["history"][:, :, 0] != bank["history"][:, :, 1]).sum(-1)
    odds = (1 / 7.0) ** d * ((8192 - 271) / (8192 - 1897)) ** (32 - d)
    close(policy["high"], odds / (1 + odds))
    p = raw["prob"][:, :, :, 1]
    joint = (bank["old"][:, None, :] != bank["truth"])[:, None, :, None, :]
    close(s["loss"][..., :5], ((p - joint) ** 2).mean(-1).mean(2))
    eq(s["correct"][..., :5], ((p > 0.5) == joint).sum(-1).mean(2))
    oracle = np.empty((512, 5, 2, 32))
    for i, j, k in np.ndindex(512, 5, 2):
        words = [""] * 32
        idx = (i, j, k, 1)
        for site, answer in zip(raw["site"][idx], raw["reply"][idx], strict=True):
            words[site] += "1" if bank["old"][i, site] != answer else "0"
        rank = bank["order"][i, :8]
        mass = _masses(tuple(words[u] for u in rank), int(bank["rho"][i, j] * 8))
        oracle[i, j, k] = mass[-1] / mass[0]
        oracle[i, j, k, rank] = [v / mass[0] for v in mass[1:-1]]
    close(s["loss"][..., 5], ((oracle - joint[..., 0, :]) ** 2).mean((2, 3)))
    eq(s["correct"][..., 5], ((oracle > 0.5) == joint[..., 0, :]).sum(-1).mean(2))

    def weighted(x):
        return (x[:, 0] * 3 + x[:, 1]) / 4

    mix = weighted(s["loss"])
    close(s["main"], mix.mean(0))
    close(s["acc"], weighted(s["correct"]).mean(0))
    delta = mix - mix[:, 4:5]
    close(s["gain"], delta.mean(0))
    ids = np.random.default_rng(946601).integers(512, size=(4096, 512))
    for j in range(6):
        close(s["bounds"][j], np.percentile(delta[:, j][ids].mean(1), [2.5, 97.5]))
    ok = all(
        s["gain"][j] >= 0.0001
        and s["bounds"][j, 0] > 0
        and s["acc"][4] + 0.1 >= s["acc"][j]
        for j in (2, 3)
    )
    assert s["restored"]
    eq(ok, s["primary"])
    extra = s["loss"].mean(0)[2:]
    close(s["excess"], extra[:, 4] - extra[:, 2])
    eq(s["transfer"], ok and max(s["excess"]) <= 0.001)
    for j, key in enumerate(("ns", "decodeNs")):
        x = raw[key][:, :, :, 1].reshape(-1, 2) / 1e3
        close(
            s["cost"][j],
            [
                x[:, 0].mean(),
                x[:, 1].mean(),
                np.median(x[:, 0]),
                np.percentile(x[:, 0], 95),
            ],
        )


def report():
    s = m.read(9466)
    check(m.read(9463), m.read(9464), m.read(9465), s)
    return {
        "run": 9467,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in range(9463, 9467)],
        "layout": "Integer transcript likelihoods, old prior, known-rate reference, first and second moments, exact rollback and gate checks.",
    }, {
        "reproduced": np.asarray(True),
        "primary": s["primary"],
        "transfer": s["transfer"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9467, "verify"), *report())
