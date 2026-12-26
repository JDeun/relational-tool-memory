"""R7092. Verify the intervention table and integrate signed choices algebraically."""

import numpy as np
import rtm_repair_gaugefix_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(7092, "verify")

STATES = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
TENTHS = np.array([0, 1, 3, 5, 10])
DIRECT = [1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14]


def check_plan(probes, policy):
    """Compare each correction with the actual two observations and one diagnosis."""
    observed, diagnosis = probes["observed"], probes["diagnosis"]
    plan = policy["plan"]
    if (
        not np.array_equal(policy["calls"], [3, 3])
        or plan.shape != (8, 2, 4, 2, 2, 2, 2, 3)
        or observed.shape != (8, 4, 2, 2)
        or diagnosis.shape != (8, 2, 2)
        or not np.isin(plan, (-1, 1)).all()
    ):
        raise ValueError("Malformed sign observations or correction table")
    # Noiseless response at orientation D is D*F for historical comparisons
    # and D for a diagnostic with an independent reference.
    for idx, sign in enumerate((1, -1)):
        if (
            not (observed[:, :, idx] == sign * STATES).all()
            or not (diagnosis[:, idx, 0] == sign).all()
        ):
            raise ValueError("Observations violate the sign model")
    for g, a, f, i, j, k, method in np.ndindex(plan.shape[:-1]):
        estimate = 1 - 2 * a if method == 0 else int(diagnosis[g, k, 0])
        expected = (
            estimate,
            estimate * observed[g, f, i, 0],
            estimate * observed[g, f, j, 1],
        )
        if not np.array_equal(plan[g, a, f, i, j, k, method], expected):
            raise ValueError("Incorrect intervention plan")


def rates(choice, index):
    """Integrate the constant, linear and product terms of a two-sign function."""
    if (
        index.shape != (256, 4)
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 32))
        or not np.isin(index[:, 1:3], (0, 1)).all()
        or choice.shape != (2, 4, 15, 256)
        or not np.isin(choice, (-1, 0, 1)).all()
    ):
        raise ValueError("Malformed request assignments or signed choices")
    # P(correct orientation) in hundredths. The historical estimate has
    # independent 10% recording and 5% mapping errors, hence 86% accuracy.
    q = np.broadcast_to(np.column_stack([np.full(5, 86), 100 - 10 * TENTHS]), (5, 5, 2))
    bad = np.broadcast_to(TENTHS[:, None, None], q.shape)
    joint = q * (10 - bad) ** 2
    both = joint + (100 - q) * bad**2
    identity = np.stack([100 * q, both, joint], axis=-1) / 10000

    truth = 1 - 2 * index[:, 2].astype(np.int64)
    pp, mm, mp, pm = np.moveaxis(choice.astype(np.int64) * truth, 1, 0)
    # Four times the constant, sum of linear coefficients and product coefficient.
    # The two history errors have equal means so only the sum is needed.
    constant = pp + mm + mp + pm
    linear = 2 * (pp - mm)
    product = pp + mm - mp - pm
    odd = ((constant == 0) & (product == 0)).all(axis=-1)

    # Corrected labels are E*U0 and E*U1. Endpoint alignment multiplies by
    # E once more. u/10 = mean(Ui), e/100 = mean(E). All counts stay integral.
    u = (10 - 2 * bad)[..., None, None, None]
    e = (2 * q - 100)[..., None, None, None]
    even = 100 * constant + u**2 * product
    odd_part = 10 * u * linear
    semantic = (40000 + 100 * even + e * odd_part) / 80000
    action = (40000 + e * even + 100 * odd_part) / 80000
    if not np.array_equal(action[:, :, 0, odd], action[:, :, 1, odd]):
        raise ValueError("Odd choices depend on the orientation estimate")
    return identity, semantic, action, odd


def expected(choice, index):
    identity, semantic, action, odd = rates(choice, index)

    def gaps(keep):
        f = semantic[0, 0][..., keep].mean(-1)
        r = action[0, 0][..., keep].mean(-1)
        return np.column_stack(
            (
                f[1, :, 9] - f[0, :, 9],
                r[1, :, 9] - r[0, :, 9],
                r[1, :, 9] - r[1][:, DIRECT].max(-1),
            )
        )

    return {
        "identity": identity,
        "semantic": semantic,
        "action": action,
        "odd": odd,
        "delta": gaps(np.ones(len(index), dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def verify(data, previous, probes, policy, score):
    check_plan(probes, policy)
    table = expected(previous["choice"], data["index"])
    odd = table.pop("odd")
    if not np.array_equal(score["odd"], odd):
        raise ValueError("Incorrect sign reversal classification")
    out = {}
    for key, value in table.items():
        reference = np.asarray(score[key])
        if reference.shape != value.shape or not np.isfinite(reference).all():
            raise ValueError(f"Invalid {key} array")
        diff = abs(value - reference)
        if diff.max() > 1e-12:
            raise ValueError(f"Incorrect {key} under the signed error law")
        out[key + "Error"] = diff.max(-1) if key in ("semantic", "action") else diff
    gap = abs(score["action"][:, :, 1] - score["action"][:, :, 0]).max((0, 1, 4))
    if (gap[odd] > 1e-12).any():
        raise ValueError("Nonzero endpoint gap for an odd reader")
    return {
        **out,
        "maxError": np.asarray(max(x.max() for x in out.values())),
        "odd": odd,
        "endpointGap": gap,
        "checked": np.asarray(sum(x.size for x in table.values()) + odd.size),
        "plans": np.asarray(policy["plan"].size // 3),
        "passed": np.asarray(True),
    }


def report():
    ids = (7081, 7084, 7087, 7090, 7091)
    paths = (
        src.prev.DEST,
        src.prev.file(7084, "policy"),
        src.probe.DEST,
        src.DEST,
        src.file(7091, "score"),
    )
    packets = [
        src.io.load(path, src.PINS[n]) for path, n in zip(paths, ids, strict=True)
    ]
    return {
        "run": 7092,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in ids],
        "layout": "Signed two-input expansion with integer coefficients. Maximum absolute errors over requests for semantic and action. Endpoint gap is the largest strategy difference over all errors and requests by model and reader.",
    }, verify(*packets)


if __name__ == "__main__":
    io.save(DEST, *report())
