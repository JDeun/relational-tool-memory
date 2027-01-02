"""R7979. Measure conditional suppression before and after one exact recheck."""

import numpy as np
import rtm_repair_memogatelearn_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS, src = p.io, p.PINS, p.src
LOCK = "40fb02b90176ca580160aac166b10b13c1d4f9295e8b9763761dd0bb7a687479"
COMMIT = "b6d6fe9ae5ad4479d22a0da78b5ce82b1f5f39fc"
DEST = p.file(7979, "score")


def _observations():
    # Joint P(truth, resulting old version, resulting recent version) at
    # each rate pair. A random check leaves the other observation untouched.
    mass = np.empty((5, 2, 2, 2, 2))
    e, f = RATES.T
    for truth, h, b in np.ndindex(2, 2, 2):
        old = e if h != truth else 1 - e
        recent = f if b != truth else 1 - f
        mass[:, truth, 0, h, b] = old * recent / 2
        mass[:, truth, 1, h, b] = ((h == truth) * recent + (b == truth) * old) / 4
    np.testing.assert_allclose(mass.sum((1, 3, 4)), 1, atol=1e-12, rtol=0)
    return mass


def _decisions(x, actions):
    v = x["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Expected seventeen ternary reader decisions")
    if (
        actions.shape != (3, 169, 64, 2, 2, 2, 3)
        or actions.dtype.kind not in "iu"
        or actions.min() < 0
        or actions.max() > 2
    ):
        raise ValueError("Invalid suppression codes")
    np.testing.assert_array_equal(x["rates"], RATES)
    i, j, profile = p.audits()
    np.testing.assert_array_equal(x["profile"], profile)
    audit = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    np.testing.assert_allclose(audit.sum(0), 1, atol=1e-12, rtol=0)
    # The audit-only control suppresses the less reliable slot only when
    # the count gap is at least two. The middle profile retains both.
    audit_code = np.array([1, 0, 2])[profile][None, :, None, None, None, None, None]
    current = v[:, profile]
    internal = current[..., [0, 14, 15]]
    ridge = current[..., [8, 11, 12]]
    selected = np.take_along_axis(internal, actions[:2], axis=-1)
    direct = np.take_along_axis(ridge, actions[2:3], axis=-1)
    votes = np.concatenate(
        (
            selected[..., :1],
            internal,
            np.take_along_axis(internal, audit_code, -1),
            selected[..., 1:],
            current[..., [1, 2, 5, 6, 7, 8]],
            direct,
            ridge[..., 1:],
            np.take_along_axis(ridge, audit_code, -1),
        ),
        -1,
    )
    return votes, audit


def outcomes(x, a):
    actions = a["actions"]
    votes, audit = _decisions(x, actions)
    mass = _observations()
    # Index both action and vote by the resulting pair, never by the
    # pre-check pair. Marginalizing the old overwritten value is exact.
    field = votes.reshape(2, 169, 16, 4, 2, 2, 2, 19).mean((3, 4))
    credit = (mass[:, 0] - mass[:, 1]) / 2
    g = 0.5 + np.einsum("ar,rchb,mafhbk->mfrck", audit, credit, field, optimize=True)
    counts = np.eye(3, dtype=bool)[actions].mean((2, 3))
    frequency = np.einsum(
        "ar,rchb,dahbuv->drcuv", audit, mass.sum(1), counts, optimize=True
    )
    np.testing.assert_allclose(frequency.sum(-1), 1, rtol=0, atol=1e-12)
    return g, frequency


def evaluate(x, a):
    g, freq = outcomes(x, a)
    avg = g.mean(2)
    primary = avg[..., 0, :1]
    full = primary - avg[..., 0, 1:2]
    gain = primary - avg[..., 0, 2:7]
    lead = primary - avg[..., 0, 7:]
    guard = avg[..., 1, :1] - avg[..., 1, 1:2]
    af, ag, ad, ac = map(adjusted, (full, gain, lead, guard))

    def passed(diff, prob, threshold):
        return (diff.mean(1) >= threshold - 1e-12).all(1) & (prob <= 0.05).all(1)

    signal = passed(full, af, 0.005)
    keep = signal & passed(gain, ag, 0.005) & (guard.mean(1)[:, 0] >= -0.01 - 1e-12)
    direct = passed(lead, ad, 0.02)
    return {
        "groups": g,
        "summary": avg.mean(1),
        "frequency": freq,
        "vsFull": full.mean(1),
        "againstFull": af,
        "gain": gain.mean(1),
        "adjusted": ag,
        "lead": lead.mean(1),
        "againstDirect": ad,
        "guard": guard.mean(1),
        "againstChecked": ac,
        "signal": signal,
        "keep": keep,
        "directPass": direct,
        "superior": keep & direct,
    }


def report():
    if PINS[7978] != LOCK:
        raise ValueError("Changed suppression policy")
    x = io.load(src.file(7969, "policy"), PINS[7969])
    a = io.load(p.DEST, LOCK)
    return {
        "run": 7979,
        "registration": p.REG,
        "sources": [PINS[7969], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "rates": RATES.tolist(),
        "layout": "Model, family, original rate pair, no check or one exact uniform check, reader. Frequency by Qwen/Gemma/ridge, rate pair, check condition, conditional or reduced or all-example rule, full or suppress old or suppress recent. Reapply the rule after correction. Development only.",
    }, evaluate(x, a)


if __name__ == "__main__":
    io.save(DEST, *report())
