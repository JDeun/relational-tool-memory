"""R6222. Verify costs using the signed evidence and conditional path risks."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_axis_check as check
import rtm_repair_axis_detail as detail

risk = detail.risk
plan = risk.plan
io = plan.io
PINS = plan.PINS


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=0)


def audit(h, pre, a, b, z, c):
    s = io.load(plan.rule.plan.prior.source.DEST, PINS[6175])
    normal = s[pre + "_weight"].sum(-1) / 3
    floor, _, optimal = check.bounds(normal, b["mass"][:, :, h])
    close(floor, z["floor"][:, :, h])
    for d in range(2):
        mass = b["mass"][:, :, h, d]
        law = normal[:, ::-1] if d else normal
        err = np.where(optimal, law[:, 0, None], law[:, 1, None])
        if d == 0:
            oracle = np.zeros_like(floor)
            policy = np.zeros_like(z["cost"][:, :, h, ..., 9:])
        oracle += np.einsum("tenk,tek->te", err, mass)
        y = a[pre + "_choice"]
        loss = np.einsum("ijank,n->ijak", y, law[:, 0]) + np.einsum(
            "ijank,n->ijak", ~y, law[:, 1]
        )
        policy += np.einsum("ijak,tek->teija", loss, mass)
    close(0.035 + oracle, floor)
    close(0.035 + policy, z["cost"][:, :, h, ..., 9:])
    close(0.035 + 0.75 * (1 - c["unaided"][:, :, h]), z["cost"][:, :, h])
    close(
        z["excess"][:, :, h].sum(-1), z["cost"][:, :, h] - floor[..., None, None, None]
    )
    return np.abs(oracle + 0.035 - floor).max()


def main():
    mods = (plan, risk.mass, risk, detail)
    for n, m in enumerate(mods, 6218):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, b, z, c = [io.load(m.DEST, PINS[n]) for n, m in enumerate(mods, 6218)]
    errors = [audit(h, pre, a, b, z, c) for h, pre in enumerate(plan.rule.plan.COHORTS)]
    for idx in np.ndindex(2, 2, 2, 2):
        t, h, s, i = idx
        row = z["cost"][t, 3, h, s, i]
        best = min(row[3:8])
        assert c["improved"][t, 3, h, s, i] == (row[9] <= (best + row[0]) / 2)
        assert c["distinct"][t, 3, h, s, i] == (best - row[9] >= 0.005)
        close(c["room"][t, 3, h, s, i], best - z["floor"][t, 3, h])
    print(
        "Floor error",
        max(errors),
        "improved",
        c["improved"][:, 3].sum(),
        "distinct",
        c["distinct"][:, 3].sum(),
    )


if __name__ == "__main__":
    main()
