"""R7151. Average over true error correlation without giving it to the policy."""

import numpy as np
import rtm_repair_reprobe_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7151, "score")
LOCK = "7b97b8e3e2a8e7b8ae4304b1802050a7ab439c60f9fbd7e0d43bcd2498b3a235"
COMMIT = "4d6fa85f3668d5fc080f1683f84c4f9ef63d3aa7"
GAPS = ("firstOnly", "bestOtherResidual", "bestOriginal", "bestLate", "bestExternal")


def probabilities(second):
    if second.shape != (4, 2, 2, 9, 16) or not np.isin(second, [-1, 0, 1]).all():
        raise ValueError("Invalid inspection schedule")
    # Integer joint weights in 25ths. Decisions depend on the first reply,
    # so they must be selected before summing over second replies.
    probs = np.array([4, 1])
    iid = probs[:, None] * probs[None]
    carry = np.diag(5 * probs)
    delta = carry - iid
    out = []
    for same, other in p.SCENARIOS:
        frac = np.where(second == 1, other, np.where(second == 0, same, 0))
        out.append(
            iid[None, None, :, :, None, None]
            + frac[:, :, :, None] * delta[None, None, :, :, None, None]
        )
    mass = np.stack(out).astype(np.int64)
    if not (mass.sum(4) == np.array([20, 5])[None, None, None, :, None, None]).all():
        raise ValueError("First-error marginal changed")
    return mass


def evaluate(decision, state, second, index, mix, passed):
    if (
        decision.shape != (2, 4, 2, 2, 2, 9, 25, 128)
        or state.shape != (4, 2, 2, 2, 9, 16)
        or index.shape != (128, 3)
        or mix.shape != (5, 4)
        or (mix.sum(1) != 100).any()
        or not np.isin(state, np.arange(4)).all()
        or not np.isin(decision, [-1, 0, 1]).all()
        or passed.shape != (2,)
    ):
        raise ValueError("Invalid state or choice panel")
    slot = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced follow-up slots")
    mass = probabilities(second)
    points = 1 + decision * (1 - 2 * index[:, 2])
    per = np.stack([points[..., slot == k].sum(-1) for k in range(16)], axis=-1)
    world = np.einsum("swvbcpk,mwvbcpak->swmpak", mass, per)
    expected = np.einsum("iw,swmpak->ismpak", mix, world)
    signs = p.H[state]
    tally = np.stack([(signs == z).sum(-1) for z in (1, -1, 0)], -1)
    record = np.einsum("iw,swvbcpk,wvbcpkl->ispl", mix, mass, tally) / (
        100 * 25 * 2 * 16 * 2
    )
    distinct = np.einsum("iw,swvbpk,wvbpk->isp", mix, mass.sum(4), second == 1) / (
        100 * 25 * 2 * 16
    )

    # The marginal is 20% on each fixed route. An adaptive policy may
    # choose a repeat disproportionately often after a surprising first reply.
    observed = mass[:, :, :, :, 1] * (second[None] >= 0)
    second_error = np.einsum("iw,swvbpk->isp", mix, observed) / (100 * 25 * 2 * 16)

    def contrast(subset):
        z = expected[..., subset].sum(-1)
        residual = z[..., 23]
        comparisons = np.stack(
            [
                residual[..., 1],
                residual[..., :8].max(-1),
                z[..., 0].max(-1),
                z[..., 24].max(-1),
                z[..., 1:23].max((-1, -2)),
            ],
            -1,
        )
        return (residual[..., 8, None] - comparisons) / (10000 * 8 * subset.sum())

    delta = contrast(np.ones(16, bool))
    leave = np.stack([contrast(np.arange(16) // 2 != g) for g in range(8)])
    # Use integer counts for the record risk threshold.
    wrong = np.rint(record[0, 1, :, 1] * (100 * 25 * 2 * 16 * 2)).astype(int)
    safe = (wrong[1] - wrong[8] >= 1600) and (wrong[8] <= wrong[2:7].min())
    accepted = (
        (delta[0, 1] >= 0.01) & (leave[:, 0, 1].min(0) > 0) & passed[:, None] & safe
    )
    return {
        "mean": expected.sum(-1) / (10000 * 128),
        "quality": record,
        "other": distinct,
        "secondError": second_error,
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7150] != LOCK:
        raise ValueError("Second-probe predictions changed")
    fixed = io.load(p.DEST, LOCK)
    data = io.load(p.prev.future.src.DEST, PINS[7141])
    passed = io.load(p.prev.future.src.file(7146, "verify"), PINS[7146])["passed"]
    prior = io.load(p.prev.file(7148, "score"), PINS[7148])
    result = evaluate(
        fixed["decision"],
        fixed["state"],
        fixed["second"],
        data["index"],
        fixed["mix"],
        passed,
    )
    for name in ("mean", "quality"):
        for j in range(5):
            if not np.array_equal(
                result[name][:, j, ..., 1, :], prior[name][:, 2, ..., 8, :]
            ):
                raise ValueError("Changed single-check baseline")
    return {
        "run": 7151,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7141, 7146, 7148, 7150)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "scenarios": p.SCENARIOS,
        "gaps": GAPS,
        "layout": "Expected follow-up accuracy by archive error mixture, persistent inspection error scenario, model, policy and reader. Other gives the share of all slots receiving a distinct second check. SecondError gives second probe errors per slot, zero if skipped. Quality counts both labels. Primary comparison uses mixture zero and scenario one.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
