"""R6194. Exact joint transfers from paid receipts, including uninspected paths."""

import numpy as np
import rtm_repair_switch_plan as plan

prior = plan.prior
io = plan.io
PINS = plan.PINS
DEST = plan.data.file(6194, "switch-kernel")


def transfers(grid, p, hazard):
    # Three possible observations: no purchase, report zero, report one.
    prob = np.asarray(p)
    q = 0.1 + 0.8 * prob
    like = np.stack((np.full_like(q, 0.5), 1 - q, q), 0)[..., None]
    a = grid * like
    post = a / (a + (1 - grid) * (1 - like))
    raw = hazard + (1 - 2 * hazard) * post
    target = np.clip(raw, grid[0], grid[-1])
    upper = np.clip(grid.searchsorted(target, side="right"), 1, len(grid) - 1)
    low = upper - 1
    weight = (target - grid[low]) / (grid[upper] - grid[low])
    return low, weight


def receipts(pre, b, w):
    # Output mass by visible case and observed response. No response is
    # possible without a paid action. Failures are for evaluation only.
    seen = b[pre + "_seen"]
    if seen[:, :2].any() or not (np.abs(seen[:, 2]) == 1).all():
        raise ValueError("Response before purchase")
    terminal = b[pre + "_text"][b[pre + "_final"]]
    fail = np.einsum("naij,nij->na", terminal != "", w)
    prob1 = np.einsum("nij,nij->n", seen[:, 2] > 0, w)
    row = w.sum((1, 2))
    return fail, np.stack([row, row - prob1, prob1], 0)


def transition(actions, grid, events, trans):
    n, k = actions.shape
    if not np.isin(actions, [0, 1, 2]).all() or k != len(grid):
        raise ValueError("Invalid actions")
    fail, mass = events
    lo, hiProb = trans
    purchase = actions == 2
    loss = fail[np.arange(n)[:, None], actions].sum(0)
    buy = mass[0] @ purchase
    result = np.zeros((k, k))
    rows = np.arange(k) * k
    for obs in range(3):
        joint = mass[obs, :, None] * (purchase if obs else ~purchase)
        idx = lo[obs] + rows
        frac = hiProb[obs]
        for target, amount in ((idx, joint * (1 - frac)), (idx + 1, joint * frac)):
            result += np.bincount(
                target.ravel(), weights=amount.ravel(), minlength=k * k
            ).reshape(k, k)
    np.testing.assert_allclose(result.sum(-1), 1, rtol=0, atol=1e-12)
    return result, np.stack([loss, buy], -1)


def prepare():
    return tuple(
        io.load(m.DEST, PINS[n])
        for n, m in ((6193, plan), (6175, prior.source), (6180, prior.actions))
    )


def build(pre, a, s, b, dense=False):
    grid = a["fine" if dense else "grid"]
    choices = a[pre + ("_dense" if dense else "_action")]
    p = a[pre + "_witness"]
    active = transfers(grid, p, plan.HAZARD)
    freeze = None if dense else transfers(grid, p, 0)
    w = s[pre + "_weight"] / 3
    k = len(grid)
    shape = (2, *choices.shape[:3], k)
    kernels = np.empty((*shape, k))
    rewards = np.empty((*shape, 2))
    for r in (0, 1):
        event = receipts(pre, b, w[:, ::-1] if r else w)
        for j, i, arm in np.ndindex(choices.shape[:3]):
            trans = freeze if not dense and plan.ARMS[arm] == "nodecay" else active
            kernels[r, j, i, arm], rewards[r, j, i, arm] = transition(
                choices[j, i, arm], grid, event, trans
            )
    return kernels, rewards


def report():
    a, s, b = prepare()
    out = {}
    for pre in plan.COHORTS:
        out[pre + "_kernel"], out[pre + "_reward"] = build(pre, a, s, b)
    return {
        "run": 6194,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6193, 6175, 6180)],
        "layout": "Direction, seed, model, arm, state, then next state in kernel or failure and purchase in reward. Reports are integrated only where action=2.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
