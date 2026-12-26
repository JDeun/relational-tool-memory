"""R7419. Rational peer sampling, reversed bias and explicit target outcomes."""

import numpy as np
import rtm_repair_conflictaudit_score as s
from rtm_repair_conflictaudit_counts import reference
from rtm_repair_reproduce import compare
from rtm_repair_ruleprobe_programs import pack, predict

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7419, "verify")


def audit(f, d):
    if f["peers"].shape != (8, 14):
        raise ValueError("Incomplete cross-operation evidence")
    for i, row in enumerate(f["peers"]):
        if set(row) != {j for j in range(16) if j // 2 != i}:
            raise ValueError("Held-out operation leak")
    past = (
        set(d["historyExample"][:, 0])
        | set(d["ticket"][:, 0])
        | set(d["probes"].flat)
        | set(d["anchor"][..., 0].flat)
    )
    if len(set(f["audit"]) - past) != 16:
        raise ValueError("Repeated check")
    for i, (x, pair) in enumerate(zip(f["audit"], f["replies"], strict=True)):
        keep = np.logical_and.reduce([predict(a) == pack(b) for a, b in d["anchor"][i]])
        first = d["probes"][i, d["chosen"][i, 2]]
        first_pred = predict(first)[keep]
        second_pred = predict(x)[keep]
        if len(set(first_pred)) != 2 or len(set(second_pred)) != 2:
            raise ValueError("Cannot separate the causes")
        for a, b in zip(d["observed"][i, 2], pair, strict=True):
            if not (first_pred == pack(a)).any() or not np.array_equal(
                first_pred == pack(a), second_pred == pack(b)
            ):
                raise ValueError("Different causes")


def validate(h, items, passed):
    # Enumerate first and historical correctness, without replacing by a mixing coefficient.
    z = np.zeros_like(h)
    for i, (ph, pq) in enumerate(((0.95, 0.65), (0.65, 0.95))):
        for good, check in np.ndindex(2, 2):
            w = (ph if good else 1 - ph) * (pq if check else 1 - pq)
            take = h[..., i, :]
            z[..., i, :] += w * (good * take + check * (1 - take))
    correct = items.mean(1)
    end = z[..., None, None] * correct + (1 - z[..., None, None]) * (1 - correct)
    rates = np.array(
        [
            *z[2, :, 0, :, 0].mean(1),
            (0.95 + 0.65) / 2,
            (0.65 + 0.95) / 2,
            z[2, 0, 4, :, 0].mean(),
        ]
    )
    table = np.stack([(v * items + (1 - v) * (1 - items)).mean(1) for v in rates])
    gain = np.stack([table[0, :, 0] - row[:, 0] for row in table[1:]])
    seen = rates[0] * items + (1 - rates[0]) * (1 - items)
    delta = seen[..., 0, None] - seen[..., [3, 4]]
    minimum = np.stack([np.delete(delta, i, 1).mean(1) for i in range(32)]).min(0)
    return {
        "history": h,
        "rule": z,
        "end": end,
        "primary": rates,
        "api": table,
        "gain": gain,
        "direct": np.array(rates[0] >= max(rates[1:]) + 0.01 - 1e-12),
        "transfer": (gain.min(0) >= 0.01 - 1e-12) & passed,
        "internal": (delta.mean(1) >= 0.01 - 1e-12).all(1)
        & (minimum > 0).all(1)
        & passed,
    }


def report():
    d, items, passed = s.inputs()
    audit(d, io.load(p.prior.DEST, PINS[7369]))
    h = reference()
    mirror = p.law(True)
    mirror["actions"] = p.decide(mirror)
    np.testing.assert_allclose(
        s.source(mirror), 1 - h[:, :, :, ::-1], rtol=0, atol=1e-12
    )
    y = validate(h, items, passed)
    compare(io.load(s.DEST, PINS[7418]), y)
    np.testing.assert_allclose(y["rule"][:, :, 4].mean(2), 0.8, atol=1e-12, rtol=0)
    return {
        "run": 7419,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7414, 7415, 7417, 7418)],
        "layout": "Rational sequential sampling and all ordered audit responses, mirrored copy bias, no held-out peers, replay against observed programs.",
    }, {k: y[k] for k in ("primary", "gain", "direct", "transfer", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
