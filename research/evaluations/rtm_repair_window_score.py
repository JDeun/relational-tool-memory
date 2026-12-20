"""R6167. Mix actions using the probability of each past-only decision."""

import numpy as np
import rtm_repair_balance_score as source
import rtm_repair_window_actions as actions
import rtm_repair_window_history as history

policy = history.policy
PINS = policy.PINS
io = policy.io
DEST = policy.data.file(6167, "window-score")
METHODS = ("window32", "window8", "window128", "fixed", "always", "oracle")
METRICS = ("error", "buy", "cost")


def terminal(p, b, s):
    # Equal operation weight. R6161 weights sum to one per distinct pair.
    w = s["weights"] / 3
    fail = (~b["success"]).astype(float)
    buy = np.broadcast_to(p["buy"][..., None, None], fail.shape)
    out = np.einsum(
        "rmnijk,tnij->trmk", np.stack((fail, buy, fail + 0.04 * buy), -1), w
    )
    np.testing.assert_allclose(
        out[:, 0, 0], s["avg"][:, 1, 0, 0][:, [3, 2, 4]], atol=1e-12
    )
    np.testing.assert_allclose(
        out[:, 1, 0], s["avg"][:, 1, 1, 0][:, [3, 2, 4]], atol=1e-12
    )
    np.testing.assert_allclose(
        out[:, 2, 0], s["avg"][:, 1, 0, 6][:, [3, 2, 4]], atol=1e-12
    )
    np.testing.assert_allclose(out[:, :, 1, 2], 0.14, atol=1e-12)
    np.testing.assert_allclose(
        out[:, :, :, 2].min(2), np.broadcast_to(s["floor"][:, None], (2, 3)), atol=1e-12
    )
    return out


def report():
    p, b, h, s = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6164, policy), (6165, actions), (6166, history), (6161, source))
    ]
    end = terminal(p, b, s)
    state = h["states"][:, history.L :]
    # Last comparator intentionally knows the regime, the others do not.
    mass = np.stack(
        [
            *(h[f"pmf{n}"] @ p[f"take{n}"] for n in policy.WINDOWS),
            np.zeros_like(state),
            np.ones_like(state),
            state,
        ]
    )
    actual = end[state]
    u = mass[..., None, None]
    values = (1 - u) * actual[None, ..., 0, :] + u * actual[None, ..., 1, :]
    if values.shape != (6, 2, 384, 3, 3):
        raise ValueError("Invalid metric dimensions")
    return {
        "run": 6167,
        "registration": policy.REG,
        "sources": [PINS[n] for n in (6164, 6165, 6166, 6161)],
        "methods": METHODS,
        "arms": policy.ARMS,
        "metrics": METRICS,
        "layout": "Terminal rows by regime, reader, override, metric. Mass is the probability of overriding a current agreement, not the total inspection rate. Value axes are method, sequence, position, reader and metric.",
    }, {"terminal": end, "override": mass, "value": values, "avg": values.mean((1, 2))}


if __name__ == "__main__":
    io.save(DEST, *report())
