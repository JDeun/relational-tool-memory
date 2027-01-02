"""R7027. Freeze decisions under observationally identical reporting regimes."""

from math import comb

import numpy as np
import rtm_repair_directionref_score as prior

panel, reader, tools = prior.src.panel, prior.src.reader, prior.src.tools
io, PINS = panel.io, panel.PINS
REG = "1958439cd9512128f637dacfa856082d1931e45d"
OBS = prior.src.OBS
C = np.array([0.1, 0.5])
RHO = np.array([1.0, 0.2])
FEE = 0.005
N = 8
HORIZON = 128


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-channelpilot-{label}.json"


DEST = file(7027, "policy")


def force(call):
    """Observe two active followers before and after editing one shared slot."""
    traces = []
    for i in range(N):
        states = {"cache": 1, "source": 1}
        endpoint = ("cache", "source")[i % 2]

        def observe(i=i, states=states):
            return call(i, states["cache"], 2), call((i + 1) % N, states["source"], 2)

        before = observe()
        try:
            states[endpoint] = 0
            after = observe()
        finally:
            states[endpoint] = 1
        if states != {"cache": 1, "source": 1}:
            raise ValueError("Incorrect local reset")
        inputs, outputs = zip(*(before + after), strict=True)
        changed = [outputs[j] != outputs[j + 2] for j in range(2)]
        if inputs[:2] != inputs[2:] or changed != [i % 2 == 0, i % 2 == 1]:
            raise ValueError("Wrong follower, no response or input drift")
        traces.append(outputs)
    return np.array(traces)


def worlds():
    mass = prior.distributions(OBS, C, RHO)[[0, 1], [0, 1]]
    np.testing.assert_allclose(mass[0].sum(0), mass[1].sum(0), rtol=0, atol=1e-15)
    return mass


def counts(error):
    if not np.isfinite(error).all() or not ((error >= 0) & (error <= 1)).all():
        raise ValueError("Invalid mismatch probability")
    return np.stack(
        [comb(N, k) * error**k * (1 - error) ** (N - k) for k in range(N + 1)], axis=-1
    )


def solve(mass, fee=FEE):
    """Backward induction. A child sees only the selected probe's outcome."""
    if (
        mass.shape != (2, 18)
        or not np.isfinite(mass).all()
        or not (mass > 0).all()
        or abs(mass.sum() - 1) > 1e-12
        or not np.isfinite(fee)
        or fee < 0
    ):
        raise ValueError("Invalid joint law or fee")

    def node(indices, taken):
        left, right = mass[:, indices].sum(1)
        p = left / (left + right)
        best = p * (1 - p)
        seq = np.full((len(indices), 2), -1, dtype=np.int8)
        h = np.full(len(indices), 2 * p - 1)
        step = len(taken)
        if step == 2:
            return best, seq, h
        for j in range(3):
            if j in taken:
                continue
            value = 4 * fee
            plan = seq.copy()
            forecast = h.copy()
            col = OBS[indices, j]
            for symbol in np.unique(col):
                mask = col == symbol
                ids = indices[mask]
                cost, sub, mean = node(ids, taken + (j,))
                value += mass[:, ids].sum() / (left + right) * cost
                plan[mask] = sub
                plan[mask, step] = j
                forecast[mask] = mean
            if value < best - 1e-12:
                best, seq, h = value, plan, forecast
        return best, seq, h

    return node(np.arange(18), ())


def policies():
    law = worlds()
    pilot = counts(0.05 + 0.9 * C)
    marker = counts(0.05 + 0.9 * C * RHO)
    np.testing.assert_allclose(marker[0], marker[1], atol=1e-14, rtol=0)
    posterior = np.r_[0.0, 0.5, 1.0, pilot[0] / pilot.sum(0)]
    plans = [solve(pi * law[0] + (1 - pi) * law[1]) for pi in posterior]
    value, sequence, h = (np.stack(x) for x in zip(*plans, strict=True))
    return {
        "obs": OBS,
        "mass": law,
        "pilot": pilot,
        "marker": marker,
        "posterior": posterior,
        "value": value,
        "sequence": sequence,
        "h": h.round(14),
    }


def report():
    trace = force(tools.call)
    out = policies()
    data = io.load(panel.DEST, PINS[7012])
    captures = [
        io.load(panel.file(n, m), PINS[n]) for n, m in enumerate(panel.MODELS, 7013)
    ]
    out.update(reader.decisions(data, captures, data["coef"], np.unique(out["h"])))
    out["trace"] = trace
    return {
        "run": 7027,
        "registration": REG,
        "sources": [PINS[n] for n in (7012, 7013, 7014, 7025)],
        "methods": reader.METHODS,
        "layout": "A and B, direction and (y,r,a) for mass. Trace is before and edited E,L outputs using stage 2, even rows edit cache. Pilot and marker columns count 0-8 mismatches. Posterior P(A) rows are B, unknown, A, then 0-8 forced mismatches. Sequence uses -1 stop, 0 y, 1 r, 2 a. Value excludes pilot. Frozen R7015 readers.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
