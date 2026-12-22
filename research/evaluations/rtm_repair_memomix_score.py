"""R7991. Compare five noisy recheck rules on the same seventeen readers."""

import numpy as np
import rtm_repair_memogatelearn_policy as gate
import rtm_repair_memomix_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = p.io, p.PINS
LOCK = "9fe1784a3b82891261ec5c0e8893e7b2b8845b181b4300232bd35079dee81997"
COMMIT = "56623a7624c191d5e99c6ccd138329960b325d95"
DEST = p.file(7991, "score")


def events(slot):
    # Joint distribution over original versions and whether the recheck
    # changes the selected version. Last entry is the latent truth.
    mass = np.zeros((5, 4, 2, 2, 2, 2))
    e, f = RATES.T
    for h, b, flip, t in np.ndindex(2, 2, 2, 2):
        new = (h, b)[slot] ^ flip
        original = (e if h != t else 1 - e) * (f if b != t else 1 - f)
        mass[:, :, h, b, flip, t] = (
            original[:, None] * (p.ERROR if new != t else 1 - p.ERROR) / 2
        )
    np.testing.assert_allclose(mass.sum((2, 3, 4, 5)), 1, atol=1e-12, rtol=0)
    return mass


def audits(slot):
    i, j, profile = p.audits()
    raw = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    audit = np.zeros((3, 13, 5))
    np.add.at(audit, (profile, (i, j)[slot]), raw)
    out = np.einsum("pia,kq->paqik", audit, law(12, p.ERROR))
    np.testing.assert_allclose(out.sum((0, 3, 4)), 1, atol=1e-12, rtol=0)
    return out


def integrate(m, frozen):
    np.testing.assert_array_equal(p.fingerprint(m), frozen["digest"])
    np.testing.assert_array_equal(p.read._sign(m), frozen["unchanged"])
    np.testing.assert_array_equal(p.ERROR, frozen["error"])
    np.testing.assert_array_equal(p.audits()[2], frozen["profile"])
    out = np.zeros((2, 2, 64, 2, 4, 17, 5))
    for slot in (0, 1):
        mass = events(slot)
        signed = mass[..., 0] - mass[..., 1]
        for prof, w in enumerate(audits(slot)):
            old = m[:, :, prof]
            new = np.flip(old, axis=4 + slot)
            mixed = p.read.pool(old, new, w)
            # a original rate, q recheck rate, h/b old and recent versions,
            # p panel, m model, t tool, o order, r reader, v method.
            out += np.einsum(
                "aqhb,aqpmtohbrv->pmtoqrv", signed[..., 1], mixed, optimize=True
            )
            same = signed[..., 0] * w.sum((2, 3))[..., None, None]
            original = frozen["unchanged"][:, :, prof]
            out += np.einsum("aqhb,pmtohbr->pmtoqr", same, original, optimize=True)[
                ..., None
            ]
    avg = out.reshape(2, 2, 16, 4, 2, 4, 17, 5).mean((3, 4))
    return 0.5 + avg / (2 * 2 * len(RATES))


def comparisons(g):
    if (
        g.shape != (2, 2, 16, 4, 17, 5)
        or not np.isfinite(g).all()
        or g.min() < -1e-12
        or g.max() > 1 + 1e-12
    ):
        raise ValueError("Invalid accuracy")
    fields = g.mean(3)
    delta = fields[..., 0, :1] - fields[..., 0, 1:]
    controls = np.take(fields, p.DIRECT, axis=-2).reshape(2, 2, 16, 30)
    lead = fields[..., 0, :1] - controls
    joint = fields[..., 0, :1] - fields[..., 16, :1]

    def tests(d):
        return adjusted(d.reshape(4, 16, -1)).reshape(2, 2, -1)

    within = tests(delta)
    versus = tests(lead)
    guard = (g[:, :, :, 3, 0, 0] - g[:, :, :, 3, 0, 4]).mean(2)
    rule = ((delta.mean(2) >= 0.005) & (within <= 0.05)).all(-1) & (guard >= -0.01)
    internal = rule & ((lead.mean(2) >= 0.02) & (versus <= 0.05)).all(-1)
    return {
        "groups": g,
        "summary": g.mean((2, 3)),
        "gains": delta.mean(2),
        "adjusted": within,
        "lead": lead.mean(2),
        "againstDirect": versus,
        "joint": joint.mean(2),
        "againstJoint": tests(joint),
        "guard": guard,
        "rule": rule,
        "internal": internal,
    }


def report():
    if PINS[7990] != LOCK:
        raise ValueError("Changed predictions")
    frozen = io.load(p.DEST, LOCK)
    groups = integrate(np.stack([x["margins"] for x in p.panels()]), frozen)
    for idx, (src, n) in enumerate(((gate, 7979), (p.newer, 7985))):
        ref = io.load(src.file(n, "score"), PINS[n])["groups"].mean(2)
        np.testing.assert_allclose(
            groups[idx, :, :, 0, 0, 3], ref[:, :, 1, 1], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            groups[idx, :, :, :, 0, 4],
            np.repeat(ref[:, :, 0, 1, None], 4, axis=-1),
            atol=1e-12,
            rtol=0,
        )
    return {
        "run": 7991,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (7969, 7979, 7984, 7985, 7990)],
        "readers": p.older.METHODS,
        "methods": p.read.NAMES,
        "direct": p.DIRECT,
        "layout": "Panel, model, field, fresh error rate, reader, rule. Mean over original error pairs, original time orders and checked positions. Holm families of 16 internal rule, 120 direct and four joint contrasts over both panels. Retain and replace at zero error checked against prior archives.",
    }, comparisons(groups)


if __name__ == "__main__":
    io.save(DEST, *report())
