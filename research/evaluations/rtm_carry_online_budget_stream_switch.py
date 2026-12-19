"""R5364. Switch on current duration evidence and measure reversals after arrival."""

import json

import numpy as np
import rtm_carry_online_budget_stream_bound as bound
import rtm_carry_online_budget_stream_information_score as past
import torch

REG = "32871106a50bc4207c6f8e131d4675767885bb52"
CERT = "e7efd33e4d6e48867ece7b5ec580c9bf436599e832a8e8edb79fc4f1a665dd93"
gate, prior, base, f = past.gate, past.prior, past.base, past.f
request = past.info.request
NAMES = (
    "switch",
    "off",
    "common",
    "direct",
    "other",
    "sham",
    "bilinear",
    "firstEvidence",
    "reverse",
    "frozen",
    "prior",
    "odds",
    "F",
    "first",
    "previous",
    "previousOff",
)
SHARED = [10, 11, 12, 13, 14, 15]
OLD = [11, 13, 14, 12, 0, 3]


def masks(log, steps, ix):
    h, b, q = ix
    due = steps[h, 5] + 2
    if not ((q >= due).all() and np.isfinite(log).all()):
        raise ValueError("Invalid evidence or premature read")
    current = log[1, h, b, q] > 0
    frozen = log[1, h, b, due] > 0
    first = log[0, h, b, q] > 0
    changed = (q > due) & (current != (log[1, h, b, np.maximum(q - 1, due)] > 0))
    return current, first, frozen, changed


def predict(gates, obs, raw, pred, select):
    ctx = prior.context(torch.from_numpy(obs[3]))
    old = prior.forecast(gates, ctx, raw)
    np.testing.assert_allclose(
        old[:, [0, 2, 3]], pred[:, [8, 9, 10]], atol=1e-12, rtol=0
    )
    use, first, frozen, _ = select
    off = gates[0](ctx, torch.from_numpy(raw[:, 1])).numpy()
    x = old[:, [0, 1, 2, 3, 6, 7, -1]]
    full = old[:, 0]
    odds = pred[:, 12]
    selected = np.where(use, x, odds[:, None])
    return np.stack(
        [
            selected[:, 0],
            np.where(use, off, odds),
            *selected[:, 1:6].transpose(1, 0, 2),
            np.where(first, full, odds),
            np.where(use, odds, full),
            np.where(frozen, full, odds),
            full,
            odds,
            pred[:, 13],
            pred[:, 11],
            pred[:, 0],
            pred[:, 3],
            selected[:, -1],
        ],
        axis=1,
    )


class Study(gate.Study):
    projection = None

    def __init__(self, *args):
        super().__init__(*args)
        self.population = {}
        self.totals = {}
        assert f.pred.sha(past.info.DEST) == past.PACK
        with np.load(past.info.DEST) as z:
            self.pack = z["weights"][:, :, 2]

    def measure(self, obs, raw, prev, one, y):
        h, _, q = obs[0]
        pred = predict(self.gates, obs, raw, prev, self.select)
        assert pred.shape == (3, 17, len(h)) and np.isfinite(pred).all()
        actual = y[h, q]
        err = (pred - actual) ** 2
        err[:, 5] = (err[:, 5] + err[:, -1]) / 2
        gain = (one[obs[0]] - actual) ** 2 - err[:, :-1]
        return gain

    def weight(self, mean, w, enabled):
        weighted = mean * w
        weighted[14:] = mean[14:] * enabled + mean[12] * (w - enabled)
        return weighted

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        h, b, q = obs[0]
        t = f.SCHEDULES.index(name)
        wt = self.pack[i, t]
        if self.key != (i, name):
            assert self.reader.data[-1] == request.LOGS[i]
            with np.load(request.evidence.path(5336 + i)) as z:
                self.select = masks(z["logRatio"][:, t], self.docs[i]["steps"], obs[0])
        prev = self.forecasts(i, name, obs, raw)
        gain = self.measure(obs, raw, prev, one, y)
        width = gain.shape[1]
        for e, env in enumerate(gate.risk.ENVS):
            key = env + "/" + name + "/initial"
            part = slice(i * 128, (i + 1) * 128)
            p, m = base.decisions(test[key][1], tables, cuts, seed, part)
            valid = h // 128 == e
            idx = h[valid] - 128 * e, b[valid]
            sl = slice(e * 128, (e + 1) * 128)
            w, enabled = wt[:2, h[valid], b[valid]]
            masks_here = np.stack(
                [self.masks[i][k][sl] for k in gate.direct.WINDOWS]
            ).astype(float)
            window = masks_here[:, idx[0], q[valid]]
            block = self.blocks.setdefault(key, np.zeros((16, 2, 2, width)))
            sums = self.windows.setdefault(key, np.zeros((6, 2, 2, width)))
            pop = self.population.setdefault(key, np.zeros(6))
            totals = self.totals.setdefault(key, np.zeros(4))
            if j == 0 and seed == 0:
                pop += masks_here.sum((1, 2))
                use, _, frozen, changed = self.select
                totals += np.array(
                    [
                        w.sum(),
                        w @ use[valid],
                        w @ changed[valid],
                        w @ (use != frozen)[valid],
                    ]
                )
            g = gain[:, :, valid]
            reduce = np.vstack([np.eye(4)[idx[0] // 32].T, window])
            for u, rate in enumerate(base.RATES):
                mass = prior.mass(p[1], m[1], rate)[idx].T
                if self.projection is not None:
                    self.projection(key, u, j, valid, mass, w, window)
                mean = np.einsum("rn,rmn->mn", mass, g)
                weighted = self.weight(mean, w, enabled)
                agg = reduce @ weighted.T / 5
                block[4 * i : 4 * i + 4, u, j] += agg[:4] / (32 * 64)
                sums[:, u, j] += agg[4:]


def report(path=f.ROOT / "rtm-autoresearch-5360-stream-information-score.json"):
    assert f.pred.sha(path) == bound.LOCK
    certificate = f.ROOT / "rtm-autoresearch-5363-stream-bound.json"
    assert f.pred.sha(certificate) == CERT
    study, ref, test, _ = gate.run_study(
        Study, f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    old = json.loads(path.read_text())
    proof = json.loads(certificate.read_text())
    assert (
        old["test"] == test
        and old["hashes"] == study.reader.hashes
        and old["allocations"][2] == "disagreement"
    )
    error = 0.0
    gains = {}
    for key, v in study.blocks.items():
        np.testing.assert_array_equal(study.population[key], old["population"][key])
        g = study.windows[key] / study.population[key][:, None, None, None]
        for a, b in [
            (v[..., SHARED], np.array(old["blocks"][key])[2][..., OLD]),
            (g[..., SHARED], np.array(old["gains"][key])[2][..., OLD]),
            (g[0], v.mean(0)),
        ]:
            error = max(error, float(abs(a - b).max()))
        gains[key] = g.tolist()
    assert error < 1e-12, error
    summary = prior.summarize(study.blocks, NAMES)
    assert (
        sum(len(g) for row in summary["results"].values() for g in row.values()) == 240
    )
    losses = {
        arm: int(sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in gains.values()))
        for j, arm in enumerate(ref["arms"])
    }
    comparison = {}
    for j, arm in enumerate(ref["arms"]):
        c = proof["results"][arm]
        got = float(np.stack(list(study.blocks.values()))[:, :, :, j, 0].mean())
        comparison[arm] = [got, c["rows"][c["tight"]]["bound"], c["mean"][c["target"]]]
    summary["pass"] = (
        summary["pass"]
        and not any(losses.values())
        and all(x > z for x, _, z in comparison.values())
    )
    return {
        "run": 5364,
        "registration": REG,
        "sources": [bound.LOCK, CERT, past.PACK],
        "exploratory": True,
        "test": test,
        "train": ref["train"],
        "hashes": study.reader.hashes,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "windows": gate.direct.WINDOWS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "blocks": past.allocation.lists(study.blocks),
        "gains": gains,
        "exposure": ["live", "internal", "transitions", "differentFromFirst"],
        "totals": past.allocation.lists(study.totals),
        "comparison": comparison,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
