"""R5308. Learn how much of the corrected orientation to retain from older outcomes."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_repair_consistent as prev
import torch

from research.runtime.rtm_agreement_blend import moments
from research.runtime.rtm_order_trust import OrderTrust, context, features

REG = "a10249cdca9c3d5cabff102375856fe06012b057"
LOCK = "31d979fd56da17deb1a7cc8b110590793f03c61ec491abf1878536f011308216"
partial, risk, base, f = prev.partial, prev.risk, prev.base, prev.f
pair = partial.pair
NAMES = (
    "trusted",
    "trainedRisk",
    "trainedDirect",
    "trainedOther",
    "retain",
    "ignore",
    "sham",
    "bilinear",
    "first",
    "odds",
    "F",
    "riskDirect",
    "direct",
    "otherDirect",
)


def mass(p, move, rate):
    if (
        p.shape != move.shape
        or p.shape[-1] != 3
        or not 0 <= rate <= 1
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid path")
    out = np.zeros_like(p, dtype=float)
    for r, w in enumerate((1 - rate, rate / 2, rate / 2)):
        out[..., r] += w * (1 - p[..., r])
        dest = (r + move[..., r]) % 3
        out += np.eye(3)[dest] * (w * p[..., r, None])
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-14, rtol=0)
    return out


def anchor(orders, obs, model, signal, one):
    ix, initial, current, _, delta, _ = obs
    return np.stack(
        [
            risk.evaluate(
                model,
                np.column_stack([a, risk.relation(signal, initial, current, r)]),
                one[ix],
                delta,
            )
            for r, a in enumerate(orders)
        ]
    )


def corrected(direct, raw):
    return np.clip(
        direct + ((raw - np.roll(raw, 1, 0)) + (raw - np.roll(raw, -1, 0))) / 3, 0, 1
    )


def training_panels(src, models, grouped=False):
    tables = pair.prior.calibration()
    params = pair.calibrate(tables)
    with np.load(risk.repair.run.PATH) as ar:
        writes = [ar[f"writes{i}"] for i in range(4)]
    for i, t, name, doc, (y, _), reads, obs in risk.panels(True, src):
        with patch.object(f, "value", src[0].forecast.value):
            prob, _ = f.inputs(i, doc)
        values = src[0].forecast.duration.verify(i)
        coeff = f.coefficients(i)
        orders = prev.aligned(obs, writes[i])
        ctx = context(torch.from_numpy(obs[3]))
        one = doc["one"][t]
        h, b, q = obs[0]
        gen = []
        for j, id in enumerate(risk.repair.MODELS):
            np.testing.assert_allclose(
                reads[0, j], doc["signals"][id, :, :2], atol=1e-8, rtol=0
            )
            args = {
                (r, mode): coeff[id, mode]
                for r in range(3)
                for mode in risk.repair.run.KINDS
            }
            gen.append(
                [
                    step[:, :2].copy()
                    for step in risk.repair.changes(
                        {**doc, "signals": reads[:, j]}, t, prob[t], values, args
                    )
                ]
            )
        for seed, (other, raw) in enumerate(zip(*gen, strict=True)):
            weights = []
            for env in risk.ENVS:
                w, data, _ = tables[env + "/" + name + "/initial"]
                sl = slice(i * 128, (i + 1) * 128)
                p, m = base.decisions(data, *params, seed, sl)
                weights.append(w[sl, :, None] * mass(p[1], m[1], np.mean(base.RATES)))
            weights = np.concatenate(weights)[h, b].T
            raw1 = raw[:, :2, h, b, q] + one[h, b, q]
            raw2 = other[:, 1, h, b, q] + one[h, b, q]
            if models is None:
                out = obs, ctx, (raw1[:, 0], raw1[:, 1], raw2), y[h, q], weights
                yield ((i, t, seed), out) if grouped else out
                continue
            a = anchor(orders, obs, models[1, seed, 1], reads[:, 1, seed, 1], one)
            variants = (
                corrected(a, raw1[:, 0]),
                a,
                corrected(a, raw1[:, 1]),
                corrected(a, raw2),
            )
            out = obs, ctx, variants, y[h, q], weights
            yield ((i, t, seed), out) if grouped else out
        assert seed == 4


def train(src, models):
    stats = np.zeros((4, 2, 24))
    for _, ctx, variants, target, weights in training_panels(src, models):
        for u, z in enumerate(variants):
            key, mu = features(ctx, torch.from_numpy(z))
            for r in range(3):
                stats[u] += moments(
                    key[r].numpy(), z[r], mu[0].numpy(), target, weights[r]
                )
    return stats


def forecast(gates, ctx, raw):
    z = torch.from_numpy(raw)
    tuned = [g(ctx, z[:, n]).numpy() for g, n in zip(gates, (0, 1, 2, 4), strict=True)]
    sham = [gates[0](ctx, z[:, n]).numpy() for n in (3, 9)]
    linear = gates[0](ctx, z[:, 8]).numpy()
    return np.stack(
        [
            *tuned,
            raw[:, 0],
            raw[:, 0].mean(0, keepdims=True).repeat(3, 0),
            sham[0],
            linear,
            *[raw[:, j] for j in (5, 6, 7, 1, 2, 4)],
            sham[1],
        ],
        axis=1,
    )


def aggregate(pred, ix, y, one, sham):
    h, b, q = ix
    target = y[h, q]
    err = (pred - target) ** 2
    err[:, sham] = (err[:, sham] + err[:, -1]) / 2
    gain = (one[ix] - target) ** 2 - err[:, :-1]
    rows = [
        np.bincount(h * 9 + b, v, minlength=256 * 9) for v in gain.reshape(-1, len(q))
    ]
    return np.array(rows).reshape(3, -1, 256, 9) / 64


class Study:
    def __init__(self, gates, observer=None):
        self.observer = observer
        self.gates = gates
        self.key = None
        self.blocks = {}
        self.seen = set()
        with np.load(risk.transfer.QWEN) as ar:
            self.writes = [ar[f"writes{i}"] for i in range(4)]

    def __call__(
        self,
        i,
        name,
        j,
        k,
        obs,
        models,
        reads,
        one,
        y,
        stack,
        raw,
        other,
        old,
        test,
        tables,
        cuts,
    ):
        if self.key != (i, name):
            self.key = i, name
            self.orders = prev.aligned(obs, self.writes[i])
            self.ctx = context(torch.from_numpy(obs[3]))
        assert (i, name, j, k) not in self.seen
        self.seen.add((i, name, j, k))
        h, b, q = ix = obs[0]
        a = anchor(self.orders, obs, models[1, k, 1], reads[:, 1, k, 1], one)
        v = raw[:, :, h, b, q]
        d = other[:, h, b, q]
        internal = corrected(a, v[:, 0])
        orig = np.stack(
            [
                internal,
                a,
                corrected(a, v[:, 1]),
                corrected(a, np.roll(v[:, 0], -1, 0)),
                corrected(a, d),
                *[np.broadcast_to(stack[r][ix], a.shape) for r in (5, 6, 7)],
                corrected(a, v[:, 3]),
                corrected(a, np.roll(v[:, 0], 1, 0)),
            ],
            axis=1,
        )
        if self.observer is not None:
            self.observer(i, name, j, k, obs, one, y, orig, test, tables, cuts)
        replay = aggregate(orig, ix, y, one, 3)
        np.testing.assert_allclose(replay[0], old[0], atol=1e-12, rtol=0)
        new = aggregate(forecast(self.gates, self.ctx, orig), ix, y, one, 6)
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            sl = slice(e * 128, (e + 1) * 128)
            part = slice(i * 128, (i + 1) * 128)
            p, m = base.decisions(test[key][1], tables, cuts, k, part)
            w = test[key][0][part]
            block = self.blocks.setdefault(key, np.zeros((16, 2, 2, len(NAMES) + 9)))
            for u, rate in enumerate(base.RATES):
                z = np.concatenate((new[:, :, sl], replay[:, :, sl]), axis=1)
                gain, _ = partial.corrected(z, p[1], m[1], rate)
                block[4 * i : 4 * i + 4, u, j] += (gain * w).reshape(
                    len(NAMES) + 9, 4, 32, 9
                ).sum((2, 3)).T / (5 * 16)


@torch.no_grad()
def report():
    path = f.ROOT / "rtm-autoresearch-5307-repair-consistent.json"
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    module = partial.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    stats = train(src, module.restore(data))
    gates = [OrderTrust(s) for s in stats]
    study = Study(gates)
    test = partial.report(observer=study)
    assert len(study.seen) == 80 and len(study.blocks) == 4
    err = max(
        float(np.max(abs(row[..., -9:] - ref["blocks"][k])))
        for k, row in study.blocks.items()
    )
    assert err < 1e-12, err
    blocks = {k: r[..., :-9].tolist() for k, r in study.blocks.items()}
    return {
        "run": 5308,
        "registration": REG,
        "source": LOCK,
        "train": src[-1],
        "exploratory": True,
        "seeds": partial.SEEDS,
        "draws": partial.DRAWS,
        "rates": base.RATES,
        "methods": NAMES,
        "arms": partial.routed.ARMS,
        "error": err,
        "priorError": test["error"],
        "blocks": blocks,
        "moments": stats.tolist(),
        "trust": [g.rates.tolist() for g in gates],
        **summarize(blocks),
    }


def simultaneous(x):
    assert x.shape[:3] == (2, 4, 4)
    avg = x.mean((1, 2))
    both = []
    for seed, v in zip(partial.SEEDS, x, strict=True):
        w = (
            np.random.default_rng(seed)
            .multinomial(4, [0.25] * 4, (partial.DRAWS, 4))
            .transpose(0, 2, 1)
        )
        both.append(
            (w.reshape(-1, 16) @ v.reshape(16, -1) / 16).reshape(-1, *v.shape[2:])
        )
    boot = np.stack(both, axis=1)
    se = boot.std(0, ddof=1)
    ok = (np.ptp(x, axis=1).max(1) > 0) & (se > 0)
    z = np.divide(abs(boot - avg), se, out=np.zeros_like(boot), where=ok)
    c = float(np.quantile(z.reshape(-1, avg.size).max(1), 0.95, method="higher"))
    return avg, se, ok, c


def summarize(blocks, methods=NAMES):
    width = len(methods)
    assert width >= 2 and len(set(methods)) == width
    x = np.stack(
        [[blocks[e + "/" + s + "/initial"] for s in f.SCHEDULES] for e in risk.ENVS]
    )
    assert x.shape == (2, 2, 16, 2, 2, width)
    x = x.transpose(0, 2, 1, 3, 4, 5).reshape(2, 4, 4, 2, 2, 2, width)
    x = x[..., :1] - x[..., 1:]
    avg, se, ok, c = simultaneous(x)
    assert avg.size == 16 * (width - 1)
    wins = {}
    results = {}
    for j, arm in enumerate(partial.routed.ARMS):
        wins[arm] = int((ok[:, :, :, j] & (avg[:, :, :, j] > c * se[:, :, :, j])).sum())
        for i, env in enumerate(risk.ENVS):
            for t, name in enumerate(f.SCHEDULES):
                for a, rate in enumerate(base.RATES):
                    group = {}
                    for h, method in enumerate(methods[1:]):
                        ix = (i, t, a, j, h)
                        m = avg[ix]
                        r = c * se[ix]
                        group[method] = [
                            float(m),
                            float(m - r) if ok[ix] else None,
                            float(m + r) if ok[ix] else None,
                        ]
                    results.setdefault(f"{env}/{name}/{rate}", {})[arm] = group
    return {
        "results": results,
        "critical": c,
        "wins": wins,
        "pass": all(v == 8 * (width - 1) for v in wins.values()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
