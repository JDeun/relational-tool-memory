"""Forecast the next conditional change from training pairs only."""

import json
from statistics import median

import numpy as np
import rtm_repair_memodaydory_cloudberryauk as base

SEEDS = range(382501001, 382501009)


class Forecast(base.Surprise):
    name = "forecast"

    def fit(self, records):
        super().fit(records)
        pairs = [
            (a[1:4], b[3])
            for seq in records
            for a, b in zip(seq[::2], seq[1::2], strict=False)
        ]
        x, y = map(np.asarray, zip(*pairs, strict=True))
        intercept = np.ones((len(y), 1))
        x = np.column_stack((intercept, x))
        w = np.linalg.solve(x.T @ x + np.diag([0.0, 1.0, 1.0, 1.0]), x.T @ y)
        self.cut.extend([float(y.mean()), *w.tolist(), median((x @ w).tolist())])
        return self.cut

    def signals(self, z, d, h):
        rare = z < self.cut[0] - base.EPS
        cause = d > self.cut[1] + base.EPS
        b, u, v, w, threshold = self.cut[4:]
        return b + u * z + v * d + w * h > threshold + base.EPS, rare & cause


def study(seeds):
    return base.study(seeds, Forecast())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
