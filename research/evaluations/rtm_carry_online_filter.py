"""R2078. Online exact trust under the R1904 delivery mixture and R1903 duration law."""

import numpy as np
import rtm_carry_delivery_tree as tree

# Clean, independent correct/incorrect, persistent correct/incorrect.
START = np.array([0.5, 0.2, 0.05, 0.2, 0.05])
ERROR = np.array([0, 0, 1, 0, 1])
TRANSITION = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.8, 0.2, 0.0, 0.0],
        [0.0, 0.8, 0.2, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.9375, 0.0625],
        [0.0, 0.0, 0.0, 0.25, 0.75],
    ]
)
REPLY = np.where(tree.trial.trial.REPLY > 0.5, 0.95, 0.05)


def advance(x):
    return (TRANSITION.T @ x.reshape(5, -1)).reshape(x.shape)


def filter_path(args, slots, received, verified=None):
    """Replay with an optional (check index, original bit) known from that check.

    For a late correction, replace only forecasts after the correction arrives.
    Channel advances on checks only. Duration phases advance on every active row.
    """
    first, rule, rows, steps, hazards = args
    checks = {int(t): j for j, t in enumerate(steps)}
    if not (
        len(slots) == len(steps) == len(received)
        and np.all(np.diff(steps) > 0)
        and all(0 <= t < len(rows) for t in steps)
        and np.isin(received, [0, 1]).all()
    ):
        raise ValueError("invalid check sequence")
    if verified is not None and not (
        0 <= verified[0] < len(steps) and verified[1] in (0, 1)
    ):
        raise ValueError("invalid verification")
    waiting = START[:, None] * first
    fixed = np.zeros_like(waiting)
    # channel, phase before fourth success, original rule, temporary rule
    active = np.zeros((5, 4, len(first), len(rule)))
    fault = np.zeros_like(active)
    state_bytes = sum(x.nbytes for x in (waiting, fixed, active, fault))
    outputs = []
    log = 0.0
    for t, (table, blank, point, _) in enumerate(rows):
        obs, base = table.numpy(), blank.numpy()
        if t in checks:
            j = checks[t]
            if j:
                waiting, fixed, active, fault = map(
                    advance, (waiting, fixed, active, fault)
                )
            profiles = [point] + [x for x in tree.trial.trial.POINTS if x != point]
            original = int(received[j]) ^ ERROR
            mask = REPLY[profiles[slots[j]] - 1][original]
            if verified is not None and j == verified[0]:
                mask = mask * (original == verified[1])[:, None]
        else:
            mask = np.ones((5, 16))
        normal = mask @ obs.T
        positive = mask[:, 1::2] @ obs[:, 1::2].T
        alt = mask @ base.T
        altpos = mask[:, 1::2] @ base[:, 1::2].T
        # A fault breaks the inspection link but leaves the original rule in use.
        fault *= obs.sum(-1)
        rel = waiting + fixed
        changed = active.sum(axis=(1, 2))
        broken = fault.sum(axis=(1, 3))

        def mass(p, q, rel=rel, changed=changed, broken=broken):
            return (rel * p).sum() + (changed * p).sum() + (broken * q).sum()

        total = mass(normal, alt)
        if not np.isfinite(total) or total <= 0:
            raise ValueError("zero or nonfinite observation probability")
        log += np.log(total)
        outputs.append((log, mass(positive, altpos) / total))
        if t + 1 == len(rows):
            break
        waiting *= normal / total
        fixed *= normal / total
        active *= (normal / total)[:, None, None, :]
        fault *= (alt / total)[:, None, :, None]
        # P(end after k rows) = C(k-1,3) (.25)^4 (.75)^(k-4).
        for z, h in zip((active, fault), hazards[t], strict=True):
            fixed += 0.25 * z[:, -1].sum(-1)
            for k in (3, 2, 1):
                z[:, k] *= 0.75
                z[:, k] += 0.25 * z[:, k - 1]
            z[:, 0] *= 0.75
            z[:, 0] += h * waiting[:, :, None] * rule
        waiting *= 1 - hazards[t].sum()
    return np.array(outputs).T, state_bytes
