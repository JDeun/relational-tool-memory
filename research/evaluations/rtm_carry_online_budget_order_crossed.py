"""R5313. Cross the last-layer coefficients and the origin of their input forecasts."""

import json

import numpy as np
import rtm_carry_online_budget_raw_observation as raw
import torch

REG = "2f2b5d3302f9a795463d1e81b69f6b070128f219"
LOCK = "533bafc5b0dd0a351783194e413127fba9f6fc6dd9ada9a219a120f364340513"
risk, prior, f, base = raw.risk, raw.prior, raw.f, raw.base
WEIGHTS = ("internal", "direct", "other", "noOrder")
INPUTS = ("internal", "direct", "other", "off", "bilinear")


def split(x, r):
    # Average over both paths through a 2 by 2 table.
    if x.shape[-2:] != (4, 5) or r not in (1, 2):
        raise ValueError("Expected a matched comparison")
    a, b = x[..., 0, 0], x[..., 0, r]
    c, d = x[..., r, 0], x[..., r, r]
    signal = (a - b + c - d) / 2
    coefficient = (a - c + b - d) / 2
    np.testing.assert_allclose(signal + coefficient, a - d, atol=1e-12, rtol=0)
    return np.stack([a - d, signal, coefficient], axis=-1)


def crossed(obs, z, other, models, one, y):
    seen = raw.joint.prepare(obs)
    h, b, q = obs[0]
    idx = h * 9 + b
    row = np.empty((3, 4, 5, 256, 9))
    for v, source in enumerate([z[:, 0], z[:, 1], other, z[:, 2], z[:, 3]]):
        value = raw.probability(source)
        for u, model in enumerate(models):
            pred = model(seen, value).numpy()
            if u == 3 or v == 3:
                assert abs(pred - pred[0]).max() < 1e-12
            gain = (one[obs[0]] - y[h, q]) ** 2 - (pred - y[h, q]) ** 2
            for r in range(3):
                row[r, u, v] = (
                    np.bincount(idx, gain[r], minlength=256 * 9).reshape(256, 9) / 64
                )
    return row


class Study:
    def __init__(self):
        self.blocks = {}
        self.seen = set()

    def __call__(
        self, i, name, j, k, obs, one, y, z, other, models, test, tables, cuts
    ):
        tag = i, name, j, k
        assert tag not in self.seen
        self.seen.add(tag)
        score = crossed(obs, z, other, models, one, y)
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            sl = slice(e * 128, e * 128 + 128)
            part = slice(i * 128, i * 128 + 128)
            p, m = base.decisions(test[key][1], tables, cuts, k, part)
            w = test[key][0][part]
            row = self.blocks.setdefault(key, np.zeros((16, 2, 2, 4, 5)))
            for u, rate in enumerate(base.RATES):
                mass = prior.mass(p[1], m[1], rate) * w[..., None]
                values = np.einsum("hbr,ruvhb->huv", mass, score[:, :, :, sl])
                row[4 * i : 4 * i + 4, u, j] += values.reshape(4, 32, 4, 5).sum(1) / 80


def summarize(blocks):
    x = np.stack(
        [[blocks[e + "/" + s + "/initial"] for s in f.SCHEDULES] for e in risk.ENVS]
    )
    assert x.shape == (2, 2, 16, 2, 2, 4, 5)
    x = x.transpose(0, 2, 1, 3, 4, 5, 6).reshape(2, 4, 4, 2, 2, 2, 4, 5)
    avg, se, ok, c = prior.simultaneous(x[..., :1] - x[..., 1:])
    assert avg.size == 256
    lo = avg - c * se
    hi = avg + c * se
    wins = (ok & (lo > 0)).sum((0, 1, 2, 3, 5))
    assert wins.shape == (4,)
    v = x.mean((1, 2))
    return {
        "critical": c,
        "wins": wins.tolist(),
        "pass": (wins == 64).tolist(),
        "valid": ok.tolist(),
        "estimate": avg.tolist(),
        "radius": (c * se).tolist(),
        "negative": (ok & (hi < 0)).sum((0, 1, 2, 3, 5)).tolist(),
        "components": {INPUTS[r]: split(v, r).tolist() for r in (1, 2)},
    }


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5311-raw-observation.json"):
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    assert tuple(ref["methods"]) == raw.NAMES
    models = []
    for values in ref["coefficient"]:
        m = raw.ObservationOrder(torch.zeros((36, 37), dtype=torch.float64))
        m.coefficient.copy_(torch.as_tensor(values, dtype=torch.float64))
        models.append(m)
    assert len(models) == 4 and not models[3].coefficient[4:].any()
    study = Study()
    old, _, error = raw.run(models, observer=study)
    assert len(study.seen) == 80
    for key, x in study.blocks.items():
        prev = np.array(ref["blocks"][key])
        check = x[..., [0, 1, 2, 0, 0, 3], [0, 1, 2, 3, 4, 0]]
        error = max(
            error,
            float(abs(old[key] - prev[..., :7]).max()),
            float(abs(check - prev[..., [0, 1, 2, 3, 5, 6]]).max()),
        )
    assert error < 1e-12, error
    return {
        "run": 5313,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "weights": WEIGHTS,
        "inputs": INPUTS,
        "arms": ref["arms"],
        "env": risk.ENVS,
        "schedules": f.SCHEDULES,
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "error": error,
        "blocks": {k: x.tolist() for k, x in study.blocks.items()},
        **summarize(study.blocks),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
