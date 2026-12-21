"""Frozen prefix classifiers trained only on the R6620/21 inputs."""

import numpy as np
import rtm_repair_routing_probe as probe


def intent(training, query):
    x = np.concatenate([training[:120], query]).astype(float)
    if x.shape[0] != 888 or not np.isfinite(x).all():
        raise ValueError("Wrong prefix rows")
    x = probe.unit(x - x[:120].mean(0))

    def apply(n):
        w = probe.fit(x[:120], np.r_[np.ones(n), -np.ones(120 - n)])
        return probe.predict(x[120:], w)

    return apply(48), apply(96)
