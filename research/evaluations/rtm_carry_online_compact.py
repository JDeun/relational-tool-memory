"""R2080. Project rule pairs onto conditional marginal products before each row."""

import numpy as np
import rtm_carry_online_filter as exact


def ratio(n, d):
    return np.divide(n, d, out=np.zeros_like(n), where=d > 0)


def update(old, temp, alt, sensor, normal, positive, altpos):
    """One projected Bayes update. Both marginals carry the full cell mass."""
    mass = old.sum(-1, keepdims=True)
    old_lik = np.stack((np.ones_like(alt), alt), axis=1)[:, :, None, :]
    tmp_lik = np.stack((normal, np.broadcast_to(sensor, normal.shape)), axis=1)[
        :, :, None, :
    ]
    old_obs = old * old_lik
    tmp_obs = temp * tmp_lik
    old_coef = ratio(old_obs.sum(-1, keepdims=True), mass)
    tmp_coef = ratio(tmp_obs.sum(-1, keepdims=True), mass)
    # The temporary rule predicts the target only during a real change.
    hit = (temp[:, 0] * positive[:, None] * old_coef[:, 0]).sum() + (
        old[:, 1] * altpos[:, None] * tmp_coef[:, 1]
    ).sum()
    return old_obs * tmp_coef, tmp_obs * old_coef, hit


def compact(
    args,
    slots,
    received,
    verified=None,
    *,
    forget=False,
    buckets=1,
    assign=None,
    trace=None,
):
    first, rule, rows, steps, hazards = args
    checks = dict(zip(steps, range(len(steps)), strict=True))
    if (
        len(checks) != len(slots)
        or len(checks) != len(received)
        or not np.all(np.diff(steps) > 0)
        or not np.isin(received, (0, 1)).all()
        or not all(0 <= v < len(rows) for v in steps)
        or verified is not None
        and not (0 <= verified[0] < len(steps) and verified[1] in (0, 1))
    ):
        raise ValueError("invalid observations")
    wait = exact.START[:, None] * first
    fixed = np.zeros_like(wait)
    # Channel, type (change or fault), flattened (phase, onset bucket), rule.
    old = np.zeros((5, 2, 4 * buckets, len(first)))
    temp = np.zeros_like(old)
    state_bytes = sum(v.nbytes for v in (wait, fixed, old, temp))
    out = []
    log = 0.0
    for t, (table, blank, point, _) in enumerate(rows):
        obs, base = table.numpy(), blank.numpy()
        if t in checks:
            j = checks[t]
            if j:
                wait, fixed, old, temp = map(exact.advance, (wait, fixed, old, temp))
            order = [point] + [x for x in exact.tree.trial.trial.POINTS if x != point]
            original = int(received[j]) ^ exact.ERROR
            mask = exact.REPLY[order[slots[j]] - 1][original]
            if verified is not None and verified[0] == j:
                mask = mask * (original == verified[1])[:, None]
        else:
            mask = np.ones((5, 16))
        normal = mask @ obs.T
        positive = mask[:, 1::2] @ obs[:, 1::2].T
        alt = mask @ base.T
        altpos = mask[:, 1::2] @ base[:, 1::2].T
        old, temp, hit = update(old, temp, alt, obs.sum(-1), normal, positive, altpos)
        hit += ((wait + fixed) * positive).sum()
        if trace is not None:
            trace.observe(t, t in checks, fixed, normal, positive)
        wait *= normal
        fixed *= normal
        total = wait.sum() + fixed.sum() + old.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("impossible observation")
        if trace is not None:
            trace.record(t, wait, old, total, hit)
        log += np.log(total)
        out.append((log, hit / total))
        if t + 1 == len(rows):
            break
        for v in (wait, fixed, old, temp):
            v /= total
        recovered = 0.25 * old[:, :, -buckets:].sum((1, 2))
        prior = recovered.sum(-1, keepdims=True) * rule
        returning = prior if forget else recovered
        fixed += returning
        if trace is not None:
            trace.recover(returning)
        for x in (old, temp):
            x[:, :, buckets:] = 0.75 * x[:, :, buckets:] + 0.25 * x[:, :, :-buckets]
            x[:, :, :buckets] *= 0.75
        # The hazard after row t starts an episode on row t+1.
        index = 0 if assign is None else assign(t + 1)
        if not 0 <= index < buckets:
            raise ValueError("invalid onset bucket")
        arriving = hazards[t, :, None] * wait[:, None]
        old[:, :, index] += arriving
        temp[:, :, index] += arriving.sum(-1, keepdims=True) * rule
        wait *= 1 - hazards[t].sum()
    return np.array(out).T, state_bytes
