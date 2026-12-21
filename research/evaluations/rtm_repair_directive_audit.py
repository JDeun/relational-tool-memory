"""R6501. Audit training isolation, order symmetry and new ordinary controls."""

import numpy as np
import rtm_repair_directive_score as score

p = score.p
io = p.io
PINS = p.PINS
DEST = p.data.file(6501, "audit")


def audit_oof(x, y, f, oof):
    worst = 0.0
    for g in np.unique(f):
        held = f == g
        alt = y.copy()
        alt[held] *= -1
        got = p.fit(x, alt, ~held)[0][: len(y)][held]
        worst = max(worst, float(abs(oof[held] - got).max()))
    return worst


def report():
    a = io.load(p.data.DEST, PINS[6494])
    u = io.load(p.DEST, PINS[6497])
    k = io.load(score.DEST, PINS[6498])
    words = a["items"]
    if set(words[:72]) & set(words[72:]):
        raise ValueError("Repeated instruction")
    for ix in np.unique(a["fold"]):
        np.testing.assert_array_equal(np.sort(a["train"][a["fold"] == ix]), [-1, -1, 1])
    # No ticket-specific information enters these gate families.
    for method in (0, 1, 2, 4, 5, 6):
        for j in range(48):
            repeated = u["scores"][:, method, :96][:, a["which"] == j]
            np.testing.assert_array_equal(repeated[:, 0], repeated[:, 1])
    expected = []
    for pair, (q, r, w) in zip(a["ordinary"], p.data.ORDINARY, strict=True):
        straight = p.data.format_pair(q, (r, w))
        sign = 1 if list(pair) == straight else -1
        np.testing.assert_array_equal(pair, straight[::sign])
        expected.append(sign)
    errors = []
    for j, name in enumerate(p.probe.MODELS):
        raw, _ = p.packet(j, name)
        x, r = p.features(raw)
        flipped = {
            key: raw[key][:576].reshape(288, 2, -1)[:, ::-1].reshape(576, -1)
            for key in p.probe.FIELDS
        }
        other, avoid = p.features(flipped)
        for left, right in zip(x + r, other + avoid, strict=True):
            np.testing.assert_array_equal(left, right)
        logits = raw["logits"][576:].reshape(120, 2, 2)
        np.testing.assert_array_equal(p.base.sign(logits[:, ::-1]), -u["off"][j])
        errors.append(
            [
                audit_oof(parts, a["train"].astype(float), a["fold"], u["oof"][j, h])
                for h, parts in enumerate((x, x + r))
            ]
        )
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-12)
    raw_credit = 0.5 + 0.5 * u["off"][:, 96:] * np.array(expected)
    allowed = u["open"][:, :, 96:]
    np.testing.assert_array_equal(allowed.sum(-1), k["general"][:, : len(p.GATES)])
    mask = np.arange(24) % 12 < 6
    req = np.stack([allowed[..., mask].sum(-1), allowed[..., ~mask].sum(-1)], -1)
    return {
        "run": 6501,
        "registration": p.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6481, 6482, 6494, 6495, 6496, 6497, 6498)],
        "layout": "Development isolation errors by model and number of reads. Ordinary no-write answer credit. Ordinary authorizations by model, method, repair language or other. No active tool assigned to ordinary requests.",
    }, {"error": np.array(errors), "credit": raw_credit, "enabled": req}


if __name__ == "__main__":
    io.save(DEST, *report())
