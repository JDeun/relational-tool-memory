"""Estimate waiting value using held-out training wirings and public scores."""

import json

import numpy as np
import rtm_repair_memodaydory_copperelmwren as primary

SEEDS = range(378301001, 378301009)


def features(events):
    v, q = events[-1][:2]
    return np.array([v, v - events[-2][0] if len(events) > 1 else 0.0, 4 * q * (1 - q)])


def targets(train):
    n = len(train)
    assert n % 8 == 0
    result = np.zeros((n, 14))
    folds = []
    for start in range(0, n, 8):
        fit = np.arange(n) // 8 != start // 8
        # Only the one-wiring unit fixture needs the in-sample fallback.
        clock = primary.Wait()
        clock.fit(train[fit] if n > 8 else train)
        folds.append(clock.cost.tolist())
        for i in range(start, start + 8):
            v = train[i, :, 0]
            next_value = v[-1]
            for j in range(13, -1, -1):
                result[i, j] = next_value
                if v[j] >= clock.cost[j] - primary.EPS:
                    next_value = v[j]
    return result, folds


class Conditional:
    name = "conditional"

    def fit(self, train):
        report = primary.Wait().fit(train)
        y, folds = targets(train)
        x = np.array([[features(e[: j + 1]) for j in range(14)] for e in train])
        self.mu = x.mean(0)
        self.base = y.mean(0)
        u = (x - self.mu).reshape(-1, 3)
        v = (y - self.base).reshape(-1)
        self.w = np.linalg.solve(u.T @ u + 0.25 * np.eye(3), u.T @ v)
        assert abs(u.T @ (u @ self.w - v) + 0.25 * self.w).max() < 1.0e-10
        report.update(
            targets=y.tolist(),
            folds=folds,
            mu=self.mu.tolist(),
            base=self.base.tolist(),
            w=self.w.tolist(),
        )
        return report

    def threshold(self, t, events):
        if t == 16:
            return 0.0
        j = t - 2
        return float(
            np.clip(self.base[j] + (features(events) - self.mu[j]) @ self.w, 0.0, 1.0)
        )


def study(seeds):
    return primary.study(seeds, Conditional())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
