"""Three Bernoulli arms with cumulative, sliding, or change-triggered KL indices.

Based on Besson et al., JMLR 23 (2022), Algorithm 1 and Section 6.1
https://www.jmlr.org/papers/volume23/20-1384/20-1384.pdf
and the deterministic-exploration variant in SMPyBandits:
https://github.com/SMPyBandits/SMPyBandits/blob/master/SMPyBandits/configuration_nonstationary.py

Standalone finite-budget adaptations. The index uses log(age), without
the extra log-log term from the regret analysis. Every environment uses
the same window scale, regardless of its true number of changes.
"""

from collections import deque
from functools import lru_cache
from math import ceil, expm1, log, log1p, sqrt


@lru_cache(maxsize=2)
def _xlogx(horizon):
    """Cache arithmetic constants only, independent of observations."""
    return (0.0,) + tuple(k * log(k) for k in range(1, horizon + 1))


def _upper(wins, n, age):
    """Largest q >= p with n KL(p || q) <= log(age), p = wins/n."""
    if wins == n:
        return 1.0
    if wins == 0:
        return -expm1(-log(age) / n)
    p = wins / n
    losses = n - wins
    # Cross-multiplying before bisection saves two divisions per iteration.
    bound = wins * log(p) + losses * log1p(-p) - log(age)
    low, high = p, 1.0
    for _ in range(20):
        q = (low + high) * 0.5
        if wins * log(q) + losses * log1p(-q) >= bound:
            low = q
        else:
            high = q
    return low


def _glr(prefix, xlogx):
    """Max gain of two fitted Bernoulli log likelihoods over a single one.

    Only the detector calls this, every tenth observation on this arm.
    prefix[i] counts successes in the first i observations since reset.
    """
    n = len(prefix) - 1
    wins = prefix[n]
    losses = n - wins
    pooled = xlogx[wins] + xlogx[losses] - xlogx[n]
    best = pooled
    for split in range(5, n, 5):
        a = prefix[split]
        b = split - a
        separate = (
            xlogx[a]
            + xlogx[b]
            - xlogx[split]
            + xlogx[wins - a]
            + xlogx[losses - b]
            - xlogx[n - split]
        )
        best = max(best, separate)
    return best - pooled


class Direct:
    """Choose without advancing time. Only record() consumes a supplied observation."""

    def __init__(self, mode, horizon):
        if mode not in ("local", "global", "window", "all"):
            raise ValueError("unknown direct policy")
        if not isinstance(horizon, int) or horizon < 2:
            raise ValueError("expected an integer horizon of at least two")
        self.mode = mode
        self.horizon = horizon
        self.t = 0
        self.counts = [0] * 3
        self.wins = [0] * 3
        self.last_reset = [0] * 3
        self.restarts = 0
        self.period = 0
        self.width = horizon
        if mode == "window":
            self.width = ceil(sqrt(horizon * log(horizon)))
            self.history = deque()
        elif mode in ("local", "global"):
            self.prefix = [[0] for _ in range(3)]
            self.xlogx = _xlogx(horizon)
            self.penalty = 0.5 * log(horizon)
            self._schedule()

    def _schedule(self):
        alpha = min(
            1.0, sqrt((self.restarts + 1) * 3 * log(self.horizon) / self.horizon)
        )
        self.period = ceil(3 / alpha)

    def choose(self):
        step = self.t + 1
        if self.period:
            slot = self.t % self.period
            if slot < 3:
                return slot
        if 0 in self.counts:
            return self.counts.index(0)
        choice, best = 0, -1.0
        for arm in range(3):
            age = min(step - self.last_reset[arm], self.width)
            index = _upper(self.wins[arm], self.counts[arm], age)
            if index > best:
                choice, best = arm, index
        return choice

    def record(self, action, outcome):
        """Accept the actual action, even when another policy selected it."""
        if not isinstance(action, int) or action not in (0, 1, 2):
            raise ValueError("expected a tool index from 0 to 2")
        if not isinstance(outcome, int) or outcome not in (0, 1):
            raise ValueError("expected a binary outcome")
        if self.t >= self.horizon:
            raise ValueError("action budget exhausted")
        self.t += 1
        self.counts[action] += 1
        self.wins[action] += outcome
        if self.mode == "window":
            self.history.append((action, outcome))
            if len(self.history) > self.width:
                old, reward = self.history.popleft()
                self.counts[old] -= 1
                self.wins[old] -= reward
        elif self.period:
            prefix = self.prefix[action]
            prefix.append(self.wins[action])
            n = self.counts[action]
            if n % 10 == 0 and _glr(prefix, self.xlogx) >= 1.5 * log(n) + self.penalty:
                self.restarts += 1
                self._schedule()
                for arm in range(3) if self.mode == "global" else (action,):
                    self.last_reset[arm] = self.t
                    self.counts[arm] = self.wins[arm] = 0
                    self.prefix[arm] = [0]
