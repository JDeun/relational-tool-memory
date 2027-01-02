"""R7042. Freeze which matching histories merit an active audit."""

import numpy as np
import rtm_repair_aliasbind_data as panel

io, PINS = panel.io, panel.PINS
REG = "d2fd857c39f08ea745970329fef7d59981d3a96a"
N = 64
AGREE = 0.82
FEE = 0.08
RULES = ("plan", "greedy", "always", "conflicts", "reset16")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-aliasaudit-{label}.json"


DEST = file(7042, "policy")


def environments():
    fixed = np.array([0.01, 0.30, 0.05, 0.10, 0.5, 1.0])
    out = np.tile(fixed[:, None], (1, N))
    return np.vstack([out, np.where(np.arange(N) < N // 2, out[:2], out[1::-1])])


def conditional(q):
    return (0.01 + 0.8 * q) / AGREE


def beliefs():
    n, k = np.tril_indices(N + 1)
    low, high = conditional(np.array([0.01, 0.30]))
    odds = (high / low) ** k * ((1 - high) / (1 - low)) ** (n - k)
    posterior = np.zeros((N + 1, N + 1))
    error = np.zeros_like(posterior)
    posterior[n, k] = odds / (1 + odds)
    error[n, k] = low + (high - low) * posterior[n, k]
    return posterior, error


def plan(error):
    if (
        error.shape != (N + 1, N + 1)
        or not (np.isfinite(error) & (error >= 0) & (error <= 1)).all()
    ):
        raise ValueError("Invalid conditional error")
    value = np.zeros((N + 1, N + 1, N + 1))
    buy = np.zeros((N, N + 1, N + 1), bool)
    greedy = np.zeros_like(buy)
    for t in range(N - 1, -1, -1):
        n, k = np.tril_indices(t + 1)
        e = error[n, k]
        after = value[t + 1]
        unchanged = after[n, k]
        skip = e + unchanged
        check = FEE + (1 - e) * after[n + 1, k] + e * after[n + 1, k + 1]
        buy[t, n, k] = check < skip - 1e-12
        greedy[t, n, k] = e > FEE + 1e-12
        value[t, n, k] = (1 - AGREE) * (FEE + unchanged) + AGREE * np.where(
            buy[t, n, k], check, skip
        )
    return value, buy, greedy


def report():
    posterior, error = beliefs()
    value, buy, greedy = plan(error)
    # The two historical signs and a fresh answer on conflict have the
    # same joint law across regimes once conditioned on the disagreement.
    return {
        "run": 7042,
        "registration": REG,
        "sources": [PINS[n] for n in (7036, 7039, 7040)],
        "rules": RULES,
        "layout": "Posterior of high drift and matching-receipt error by inspected agreements and mismatches. Value and buy add elapsed step first. Conflict is always checked and never updates the odds. Use the last 16 decisions with fresh counts for each reset block. Env is held by evaluation, not supplied to policy.",
    }, {
        "posterior": posterior,
        "error": error,
        "value": value,
        "buy": buy,
        "greedy": greedy,
        "env": environments(),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
