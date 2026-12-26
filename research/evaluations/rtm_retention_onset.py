"""R967. Separate rising evidence from persistence of a suspected change."""

import numpy as np
import rtm_retention_signal as signal
import torch

score, trial = signal.score, signal.trial


def solve(residual, rise, carry):
    x = np.stack([rise.ravel(), carry.ravel()], axis=1)
    r = residual.ravel()
    gram = x.T @ x / len(x)
    h = x.T @ r / len(x)
    solutions = []
    center = np.linalg.lstsq(x, r, rcond=None)[0]
    if ((0 <= center) & (center <= 1)).all():
        solutions.append(center)
    for j in range(2):
        k = 1 - j
        for endpoint in (0.0, 1.0):
            candidate = np.zeros(2)
            candidate[j] = endpoint
            if gram[k, k] > 0:
                candidate[k] = np.clip(
                    (h[k] - gram[k, j] * endpoint) / gram[k, k], 0, 1
                )
            solutions.append(candidate)

    def gain(z):
        return 2 * h @ z - z @ gram @ z

    best = max(solutions, key=gain)
    value = float(gain(best))
    np.testing.assert_allclose(
        value, (r * r - (r - x @ best) ** 2).mean(), atol=1e-13, rtol=0
    )
    assert (
        value >= -1e-13
        and value >= max(gain(np.array(z)) for z in ((1, 0), (0, 1), (1, 1))) - 1e-13
    )
    return {
        "riseCarry": best.tolist(),
        "gain": value,
        "gram": gram.tolist(),
        "linear": (2 * h).tolist(),
        "belowMargin": value < 0.0005,
    }


def policies(q):
    previous = np.zeros_like(q)
    previous[..., 1:] = q[..., :-1]
    rise = np.maximum(q - previous, 0)
    carry = np.minimum(q, previous)
    np.testing.assert_allclose(rise + carry, q, atol=1e-15, rtol=0)
    return {
        "rise": rise,
        "carry": carry,
        "positive": np.where(q > previous, q, 0.0),
        "fall": np.maximum(previous - q, 0.0),
    }


def evaluate(phase, y, off, a, q, c):
    step = policies(q)
    delta = a - off
    np.testing.assert_allclose(c, a - q * delta, atol=1e-13, rtol=0)
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    output = {}
    for name, coefficient in (step | {"soft": q}).items():
        gain = (a - y) ** 2 - (a - coefficient * delta - y) ** 2
        rows = score.contrasts(gain, phase, indices)
        for k, j in (("rule", 3), ("fault", 4)):
            mask = phase == j
            for label, cond in (
                ("First4", mask.cumsum(-1) <= 4),
                ("Later", mask.cumsum(-1) > 4),
            ):
                rows[k + "Return" + label] = score.describe(gain, mask & cond, indices)
        output[name] = rows
    output["riseVsSoft"] = score.contrasts(
        (c - y) ** 2 - (a - step["rise"] * delta - y) ** 2, phase, indices
    )
    success = all(
        score.uniform(output[k]["all"]) and output[k]["all"]["gain"] >= 0.0005
        for k in ("rise", "riseVsSoft")
    )
    success = (
        success
        and output["rise"]["rule"]["bounds"][0] > 0
        and all(
            output["rise"][k]["gain"] >= 0
            for k in ("fault", "ruleReturn", "faultReturn")
        )
    )
    return {
        "results": output,
        "pass": success,
        "upper": solve(a - y, step["rise"] * delta, step["carry"] * delta),
    }


def load_data():
    entries, key = trial.load()
    groups = []
    checks = []
    for v in trial.versions:
        if (v - 949) % 8 >= 4:
            continue
        worlds = []
        for j in (v, v + 4):
            e = entries[str(j)]
            y = trial.decode(j, e, key, trial.b.fresh.read(trial.target(j)))
            x = np.array([cell["p"] for cell in e["cells"]])
            checks.append(
                [
                    np.isin(np.arange(64), cell["steps"])
                    for flag, cell in zip(e["matched"], e["cells"], strict=True)
                    if flag
                ]
            )
            worlds.append(
                np.stack([trial.plan.phases(j, e), y, *np.moveaxis(x[:, :4], 1, 0)], 1)[
                    e["matched"]
                ]
            )
        groups.append(np.stack(worlds, 1))
    data = np.asarray(groups).reshape(2, 4, 8, 2, 6, 64)
    checked = np.asarray(checks).reshape(2, 4, 2, 8, 64).swapaxes(2, 3)
    return key, np.moveaxis(data, -2, 0), checked


def report():
    key, values, _ = load_data()
    return {
        "run": 967,
        "newTargets": 0,
        "commitment": key,
        **evaluate(*values),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
