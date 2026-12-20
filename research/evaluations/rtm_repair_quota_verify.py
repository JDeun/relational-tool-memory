"""R6217. Verify the forced-purchase paths and disagreements from the hidden law."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_match_check as law
import rtm_repair_quota_detail as detail

path = detail.path
risk = path.risk
rule = detail.rule
io = rule.io
PINS = rule.PINS


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def compare_risk(expected, r):
    close(expected[..., 0], r[..., :9].swapaxes(1, 2))
    close(expected[:, 0, :, 1], r[..., 9])


def audit(world, q, x, s, z, y, pre):
    masks = q["mask"]
    choice = x[pre + "_choice"]
    weights = s[pre + "_weight"] / 3
    k = z[pre + "_kernel"]
    r = z[pre + "_reward"]
    for j, i in np.ndindex(2, 2):
        answers = choice[j, i]
        actions = np.broadcast_to(
            np.array([False, True])[:, None, None], (2, *answers.shape[1:])
        )
        for d, w in enumerate((weights, weights[:, ::-1])):
            expected = law.check(actions, answers, w)
            compare_risk(expected, r[d, :, j, i])
            for l, idx in enumerate((4, 7)):
                mismatch = answers[0] != answers[idx]
                wins = (answers[0] & mismatch).T @ w[:, 1].sum(1)
                wins += (~answers[0] & mismatch).T @ w[:, 0].sum(1)
                close(mismatch.T @ w.sum((1, 2)), r[d, 0, j, i, :, 10 + 2 * l])
                close(wins, r[d, 0, j, i, :, 11 + 2 * l])
    errors = []
    for j, i, phase in np.ndindex(2, 6, 4):
        prob = np.eye(129)[64]
        measured = y[pre + "_value"][j, i, phase]
        close(measured[..., 9].sum(0), 32)
        for t, d in enumerate(world[j, i]):
            paid = int(t % 4 == phase)
            assert paid == masks[phase, t]
            expected = prob @ r[d, paid]
            errors.append(np.abs(expected - measured[t]).max())
            prob = prob @ k[d, paid]
        close(prob, y[pre + "_last"][j, i, phase])
    return max(errors)


def main():
    mods = (rule, risk, path, detail)
    for n, m in enumerate(mods, 6213):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, z, y, d = [io.load(m.DEST, PINS[n]) for n, m in enumerate(mods, 6213)]
    _, s, _ = risk.kernel.prepare()
    x = io.load(rule.match.DEST, PINS[6208])
    gap = max(audit(a["world"], a, x, s, z, y, pre) for pre in rule.plan.COHORTS)
    close(gap, 0)
    cost = d["cost"]
    close(d["mean"][..., 9], 0.25)
    close(cost, 0.75 * (1 - d["unassisted"]) + 0.25 * 0.14)
    close(cost[:, 3], cost[:, :3].mean(1))
    close(
        d["gain"],
        np.minimum.reduce([cost[..., j] for j in (3, 4, 5, 6, 7)]) - cost[..., 0],
    )
    close(d["memory"], cost[..., 8] - cost[..., 0])
    close(
        cost[..., [4, 7]] - cost[..., :1], 0.75 * d["disagree"] * (2 * d["winrate"] - 1)
    )
    np.testing.assert_array_equal(d["useful"], d["memory"] >= 0.03)
    np.testing.assert_array_equal(d["distinct"], d["useful"] & (d["gain"] >= 0.005))
    print(
        "Path error",
        gap,
        "vs bare",
        d["useful"][:, 3].sum(),
        "unique",
        d["distinct"][:, 3].sum(),
    )


if __name__ == "__main__":
    main()
