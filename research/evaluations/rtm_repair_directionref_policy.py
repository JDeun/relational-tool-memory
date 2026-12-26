"""R7024. Replace the second live pair with a known-direction reference."""

from itertools import product

import numpy as np
import rtm_repair_rolepanel_data as panel
import rtm_repair_rolepanel_tools as tools
import rtm_repair_roletrust_policy as reader

io, PINS = panel.io, panel.PINS
REG = "79e04cbd5d10719c297dab2a197b07fff3aec09a"
C = np.array([0.0, 0.3, 0.5])
RHO = np.arange(5) / 4
OBS = np.array(list(product((-1, 0, 1), (-1, 0, 1), (-1, 1))))
RULES = ("reference", "first", "firstCalibrated", "bothCalibrated", "neutral", "both")
CALLS = np.array([8, 8, 8, 8, 0, 8])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-directionref-{label}.json"


DEST = file(7024, "policy")


def reference(call):
    traces = []
    for i, j in np.ndindex(8, 2):
        states = (0, j, 1 - j, 0)
        rows = [call(i, state, 1) for state in states]
        inputs, outputs = zip(*rows, strict=True)
        left = outputs[0] != outputs[1]
        right = outputs[2] != outputs[3]
        if (
            len(set(inputs)) != 1
            or outputs[0] != outputs[3]
            or (left, right) != (bool(j), not j)
        ):
            raise ValueError("Unreliable reference operation")
        traces.append(outputs)
    return np.asarray(traces).reshape(8, 2, 4)


def beliefs(obs, c):
    if (
        obs.ndim != 2
        or obs.shape[1] != 3
        or not np.isin(obs, (-1, 0, 1)).all()
        or not obs[:, 2].all()
    ):
        raise ValueError("Expected two live observations and one signed control")
    if not np.isfinite(c).all() or (c < 0).any() or (c > 0.5).any():
        raise ValueError("Invalid reversal rate")
    y, r, a = obs.T
    first = 0.9 * np.where(y != 0, y, r)
    both = np.where(y * r == 0, first, (y + r) * 90 / 181)
    return np.stack(
        [
            np.stack(
                [
                    0.81 * y * a,
                    first,
                    alpha * first,
                    alpha * both,
                    np.zeros_like(first),
                    both,
                ]
            )
            for alpha in 1 - 2 * c
        ]
    ).round(14)


def report():
    trace = reference(tools.call)
    h = beliefs(OBS, C)
    grid = np.unique(h)
    data = io.load(panel.DEST, PINS[7012])
    captures = [
        io.load(panel.file(n, model), PINS[n])
        for n, model in enumerate(panel.MODELS, 7013)
    ]
    out = reader.decisions(data, captures, data["coef"], grid)
    out.update(trace=trace, c=C, rho=RHO, obs=OBS, h=h, calls=CALLS)
    return {
        "run": 7024,
        "registration": REG,
        "sources": [PINS[n] for n in (7012, 7013, 7014)],
        "methods": reader.METHODS,
        "rules": RULES,
        "layout": "Trace by tool, side of known change (0=right,1=left), call. Observation columns are first live, second live and direction reference. Only one of the last two is used per rule. H by reversal rate, rule and observation. Reader layout as R7015, with a new grid.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
