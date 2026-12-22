"""R8009. Average source-conditioned replacements over all audit triples."""

import numpy as np
import rtm_repair_memowitnesscal_policy as p
from rtm_repair_memomix_policy import ERROR
from rtm_repair_memomix_score import events
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = p.io, p.PINS
LOCK = "d5d62f611fcb757d2a89b726f8129beb99f9dd5301326071d9a739b5f716bb30"
COMMIT = "791c3c7a1f2b9152185c8f4881d9aafd398bf32a"
DEST = p.file(8009, "score")


def routes(action):
    i, j = np.indices((13, 13))
    prof = np.eye(3)[np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))]
    priors = np.einsum(
        "ia,ja,ijp->paij", law(12, RATES[:, 0]), law(12, RATES[:, 1]), prof
    )
    fresh = law(12, ERROR)
    apply = np.einsum(
        "paij,kq,ijkscv->paqscv", priors, fresh, action.astype(float), optimize=True
    )
    differ = np.einsum(
        "paij,kq,ijkscv->paqscv",
        priors,
        fresh,
        (action != action[..., :1]).astype(float),
        optimize=True,
    )
    return priors.sum((2, 3)), apply, differ


def integrate(x):
    totals, apply, differ = routes(x["action"])
    old, new = np.moveaxis(x["endpoints"].astype(float), -2, 0)
    fields = np.zeros((2, 16, 4, 8, 5))
    changed = np.zeros_like(fields)

    def avg(v):
        return v.reshape(2, 3, 16, 8, 2, 2, 8).mean(3)

    for s in range(2):
        counts = events(s)
        signed = counts[..., 0] - counts[..., 1]
        initial = old[..., s, :]
        fields += np.einsum(
            "pa,aqhb,mpfhbr->mfqr", totals, signed.sum(-1), avg(initial), optimize=True
        )[..., None]
        gain = new[..., s, :] - initial
        for code in range(3):
            mask = (x["witness"][..., s] == code - 1)[..., None]
            fields += np.einsum(
                "paqv,aqhb,mpfhbr->mfqrv",
                apply[:, :, :, s, code],
                signed[..., 1],
                avg(gain * mask),
                optimize=True,
            )
            changed += np.einsum(
                "paqv,aqhb,mpfhbr->mfqrv",
                differ[:, :, :, s, code],
                counts[..., 1, :].sum(-1),
                avg((gain != 0) * mask),
                optimize=True,
            )
    groups = 0.5 + fields / (4 * len(RATES))
    changed /= 2 * len(RATES)
    if np.any(abs(groups - groups[..., :1]) > changed + 1e-12):
        raise ArithmeticError("Changed-vote bound")
    return {"groups": groups, "changed": changed, "summary": groups.mean((1, 2))}


def evaluate(x):
    y = integrate(x)
    g = y["groups"]
    fields = g.mean(2)
    alt = np.concatenate(
        [
            fields[..., 0, 1:],
            fields[..., 1:7, :].reshape(2, 16, 30),
            fields[..., 7, :1],
        ],
        -1,
    )
    diffs = fields[..., 0, :1] - alt
    gain = diffs.mean(1)
    prob = np.concatenate([adjusted(a) for a in np.split(diffs, [4, 34], axis=-1)], -1)
    guard = (g[:, :, 3, 0, 0] - g[:, :, 3, 0, 4]).mean(1)
    promote = ((gain[:, :4] >= 0.005) & (prob[:, :4] <= 0.05)).all(1) & (guard >= -0.01)
    internal = promote & ((gain[:, 4:34] >= 0.02) & (prob[:, 4:34] <= 0.05)).all(1)
    return {
        **y,
        "gain": gain,
        "adjusted": prob,
        "guard": guard,
        "promote": promote,
        "internal": internal,
    }


def report():
    if PINS[8008] != LOCK:
        raise ValueError("Rule changed")
    x = io.load(p.DEST, LOCK)
    return {
        "run": 8009,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "readers": p.READERS,
        "rules": p.RULES,
        "layout": "Model, field, fresh error, reader, replacement rule. Changed is relative to the calibrated rule of that reader. Internal rule, competing readers, drop joint form Holm families of 8, 60, 2.",
    }, evaluate(x)


if __name__ == "__main__":
    io.save(DEST, *report())
