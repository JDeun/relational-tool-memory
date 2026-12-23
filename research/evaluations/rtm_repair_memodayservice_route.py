"""Online routing for one eight-policy group and its three SQL observations."""

import numpy as np
import torch
from rtm_repair_memodaycohort_layer import make_state
from rtm_repair_memodaymigration_policy import BITS, posterior
from rtm_repair_memodaymigration_sql import _index
from rtm_repair_memodaymigration_tree import plan

_HISTORY = """
SELECT a, b, CASE WHEN old = error THEN a ELSE b END, changed
FROM orders JOIN policies USING (policy)
WHERE policy >= ? AND policy < ? AND step < 2
ORDER BY policy, step
"""


def _mixed(history, changed):
    """Same two shared-switch hypotheses as migration_policy.priors, one group."""
    counts = (history[..., 1] == history[..., 2]).sum(axis=1)
    old = np.array([1 / 17, 0.5, 16 / 17])[counts]

    def joint(rate):
        p = np.where(changed, old * (1 - rate) + (1 - old) * rate, old)
        return np.where(BITS, p, 1 - p).prod(-1)

    return (joint(0.2) + joint(0.8)) / 2


def observe(db, g, errors):
    """Read local receipts and follow the tree using each actual reply."""
    start = 8 * _index(g, "group", 8)
    errors = np.asarray(errors)
    if errors.shape != (3,) or errors.dtype.kind != "b":
        raise ValueError("Expected three boolean probe errors")
    rows = db._connection().execute(_HISTORY, (start, start + 8)).fetchall()
    rows = np.asarray(rows, dtype=np.int64).reshape(8, 2, 4)
    history = rows[:, :, :3]
    changed = rows[:, 0, 3]
    prior = _mixed(history, changed)
    _, tree = plan(prior, "free")
    actions = np.empty(3, dtype=np.int64)
    replies = np.empty((3, 3), dtype=np.int64)
    attempts = [0] * 8
    node = 0
    for t, error in enumerate(errors):
        a = int(tree[node])
        actions[t] = a
        replies[t] = db.query(start + a, attempts[a], error)
        attempts[a] += 1
        node = 2 * node + 1 + int(replies[t, 1] == replies[t, 2])
    return history, changed, prior, actions, replies


def predict(observation, mode, router=None):
    """Return the eight source-B probabilities used for the next 32 reports."""
    history, changed, prior, actions, replies = observation
    if mode == "analytic":
        return posterior(prior, actions, replies[:, 1] == replies[:, 2])
    if mode not in ("off", "aligned", "external") or router is None:
        raise ValueError("Expected analytic or a router for off, aligned or external")
    state = make_state(history, changed, actions, replies)
    # Queue the host-to-device transfer before the state copy and forward pass.
    router.write(torch.from_numpy(state).to(router.coefficient, non_blocking=True))
    logits = router("aligned" if mode == "external" else mode)
    z = logits.detach().cpu().numpy().astype(np.float64)
    return 1 / (1 + np.exp(-z))
