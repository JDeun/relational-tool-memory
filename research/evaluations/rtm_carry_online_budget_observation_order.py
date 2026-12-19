"""R5310. Calibrate new evidence separately from a corrected cause order."""

import json

import numpy as np
import rtm_carry_online_budget_order_bound as bound
import torch

from research.runtime.rtm_observation_order import (
    ObservationOrder,
    accumulate,
    observed,
)

REG = "e7ca0a3e5c3c7779ee4404bb7ebdb3aed8672907"
prior, risk, f, base = bound.prior, bound.risk, bound.f, bound.base
NAMES = (
    "joint",
    "risk",
    "direct",
    "other",
    "off",
    "sham",
    "bilinear",
    "noOrder",
    "prior",
    "priorDirect",
    "priorOther",
    "first",
    "odds",
    "F",
)
VARIANTS = (0, 1, 2, 4)


def prepare(obs):
    return observed(torch.from_numpy(obs[3]), torch.from_numpy(obs[5]))


def train(ref):
    module = bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = torch.zeros((4, 36, 37), dtype=torch.float64)
    old = np.zeros((4, 2, 24))
    for obs, ctx, variants, target, weights in prior.training_panels(
        src, module.restore(data)
    ):
        seen = prepare(obs)
        for u, z in enumerate(variants):
            value = torch.from_numpy(z)
            stats[u] += accumulate(
                seen, value, torch.from_numpy(target), torch.from_numpy(weights)
            )
            key, mu = prior.features(ctx, value)
            for r in range(3):
                old[u] += prior.moments(
                    key[r].numpy(), z[r], mu[0].numpy(), target, weights[r]
                )
    np.testing.assert_array_equal(old, ref["moments"])
    return [ObservationOrder(s) for s in stats] + [ObservationOrder(stats[0], False)]


def prior_data():
    path = f.ROOT / "rtm-autoresearch-5308-order-trust.json"
    assert f.pred.sha(path) == bound.LOCK
    return json.loads(path.read_text())


def forecast(obs, raw, models, gates):
    seen = prepare(obs)
    ctx = prior.context(torch.from_numpy(obs[3]))
    z = torch.from_numpy(raw)
    primary = [models[u](seen, z[:, r]) for u, r in enumerate(VARIANTS)]
    old = [gates[u](ctx, z[:, VARIANTS[u]]) for u in (0, 2, 3)]
    return torch.stack(
        [
            *primary,
            models[0](seen, z[:, 1]),
            models[0](seen, z[:, 3]),
            models[0](seen, z[:, 8]),
            models[4](seen, z[:, 0]),
            *old,
            z[:, 5],
            z[:, 6],
            z[:, 7],
            models[0](seen, z[:, 9]),
        ],
        1,
    ).numpy()


class Study:
    def __init__(self, models, gates, source, predictor=forecast):
        self.predictor = predictor
        self.models = models
        self.gates = gates
        self.masks = [row[1] for row in source[2]]
        self.blocks = {}
        self.windows = {}
        self.counts = {}

    def forecasts(self, i, name, obs, raw):
        return self.predictor(obs, raw, self.models, self.gates)

    def details(self, pred, first, target):
        return (first - target) ** 2 - (pred[:, [0, 8]] - target) ** 2

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        pred = self.forecasts(i, name, obs, raw)
        h, b, q = obs[0]
        gain = prior.aggregate(pred, obs[0], y, one, 5)
        target = y[h, q]
        detail = self.details(pred, one[obs[0]], target)
        width = gain.shape[1]
        masks = self.masks[i]
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            part = slice(i * 128, (i + 1) * 128)
            sl = slice(e * 128, (e + 1) * 128)
            p, m = base.decisions(test[key][1], tables, cuts, seed, part)
            w = test[key][0][part]
            block = self.blocks.setdefault(key, np.zeros((16, 2, 2, width)))
            sums = self.windows.setdefault(key, np.zeros((6, 2, 2, detail.shape[1])))
            counts = self.counts.setdefault(key, np.zeros(6))
            valid = h // 128 == e
            selected = h[valid] - 128 * e, b[valid]
            window = np.stack(
                [masks[k][h[valid], q[valid]] for k in bound.WINDOWS]
            ).astype(float)
            if j == 0 and seed == 0:
                counts += np.stack(
                    [masks[k][sl].sum(1) @ w.sum(1) for k in bound.WINDOWS]
                )
            for u, rate in enumerate(base.RATES):
                v, _ = prior.partial.corrected(gain[:, :, sl], p[1], m[1], rate)
                block[4 * i : 4 * i + 4, u, j] += (v * w).reshape(width, 4, 32, 9).sum(
                    (2, 3)
                ).T / (5 * 16)
                mass = prior.mass(p[1], m[1], rate)[selected].T * w[selected]
                scores = np.einsum("rn,rmn->nm", mass, detail[:, :, valid])
                sums[:, u, j] += window @ scores / 5


def check(study, ref, ceiling):
    err = 0.0
    windows = {}
    for key, v in study.blocks.items():
        old = np.array(ref["blocks"][key])
        err = max(err, float(abs(v[..., 8:14] - old[..., [0, 2, 3, 8, 9, 10]]).max()))
        counts = study.counts[key]
        assert (counts > 0).all()
        np.testing.assert_allclose(
            counts, np.sum(ceiling["results"][key]["counts"], 0), rtol=0, atol=1e-9
        )
        score = study.windows[key] / counts[:, None, None, None]
        err = max(
            err,
            float(abs(score[0, ..., :2] - v.mean(0)[..., [0, 8]]).max()),
            float(
                abs(
                    score[..., 1] - np.array(ceiling["results"][key]["gain"])[..., 0]
                ).max()
            ),
        )
        windows[key] = score.tolist()
    assert len(windows) == 4 and err < 1e-12, err
    return windows, err


@torch.no_grad()
def report():
    ref = prior_data()
    path = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    lock = "98d4351b090934928d658e9dd1cc9296898f749e5439509205ec6f55266b51ee"
    assert f.pred.sha(path) == lock
    ceiling = json.loads(path.read_text())
    models = train(ref)
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    source = risk.load(False)
    study = Study(models, gates, source)
    replay = prior.Study(gates, observer=study)
    previous = prior.partial.report(observer=replay, source=source)
    assert len(replay.seen) == 80
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    windows, error = check(study, ref, ceiling)
    summary = prior.summarize(blocks, NAMES)
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5310,
        "registration": REG,
        "sources": [bound.LOCK, lock],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "coefficient": [m.coefficient.tolist() for m in models],
        "blocks": blocks,
        "windows": bound.WINDOWS,
        "windowMethods": ["joint", "prior"],
        "gains": windows,
        "losses": losses,
        "error": error,
        "priorError": previous["error"],
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
