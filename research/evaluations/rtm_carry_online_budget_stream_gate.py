"""R5352. Use completed pairs to switch between R5348 and a fixed direct rule."""

import json

import numpy as np
import rtm_carry_online_budget_factored_score as model
import rtm_carry_online_budget_stream_outcomes as pairs
import torch

REG = "daf77f30608762ab4f5ab0afdedd84d152c498f5"
LOCK = "d59b31164c7e09d9a02b2fc25fc42573d1bf083009cea9c865371d412128c1f9"
direct, prior, risk, f = model.direct, model.prior, model.risk, model.f
base = model.local.base
SWITCH = [0, 1, 2, 3, 4, 5, 7, 15, 16, 17]
ALWAYS = [0, 8, 11, 12, 13, 19]
NAMES = (
    *(model.NAMES[m] for m in SWITCH),
    "always",
    "prior",
    "first",
    "odds",
    "F",
    "reset",
    "decayGate",
    "persistentGate",
    "hedge",
)


def compress(h, b, w, p):
    if h.shape != b.shape or h.shape != w.shape or p.shape != (3, *h.shape):
        raise ValueError("Inconsistent paths")
    if not (np.isfinite(p).all() and ((w >= 0) & (w <= 1)).all()):
        raise ValueError("Invalid weights")
    weights = np.concatenate([w[None], w * (p >= 0.5)])
    keys = (9 * h + b).ravel()
    return (
        np.array(
            [np.bincount(keys, v.ravel(), minlength=256 * 9) for v in weights]
        ).reshape(4, 256, 9)
        / h.shape[1]
    )


def routing_inputs(i, t, doc):
    order, b = pairs.stream.paths((5336 + i) * 100 + 1)
    h = order + 32 * np.arange(8)[:, None, None]
    with np.load(direct.evidence.path(5336 + i)) as z:
        r = z["logRatio"][0, t, h, b, 63]
    p = pairs.priors(r)[[0, 1, 3]]
    np.testing.assert_array_equal(p[..., ::2], p[..., 1::2])
    np.testing.assert_allclose(p[..., 0], 0.5, rtol=0, atol=1e-14)
    w = pairs.allocation(doc["error"][t, h, b])
    return h, b, w, p


def routes(i, t, doc):
    result = compress(*routing_inputs(i, t, doc))
    np.testing.assert_array_equal(result[0].reshape(8, -1).sum(-1), 16.0)
    assert (result[1:] <= result[0]).all()
    return result


def weighted(gain, weights):
    # Select on each replay before averaging squared losses.
    total, enabled, decay, persistent = weights
    fixed = gain[13]
    fallback = fixed * total
    return np.concatenate(
        [
            fallback + (gain[SWITCH] - fixed) * enabled,
            total * gain[ALWAYS],
            fallback + (gain[0] - fixed) * np.stack([decay, persistent]),
        ]
    )


class Study(model.Study):
    route = staticmethod(routes)

    def __init__(self, models, gates, src, layers):
        super().__init__(models, gates, src, layers)
        self.docs = src[1]
        self.usage = {}

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        if self.key != (i, name):
            self.weights = self.route(i, f.SCHEDULES.index(name), self.docs[i])
        pred = self.forecasts(i, name, obs, raw)
        h, b, q = obs[0]
        actual = y[h, q]
        gain = (one[obs[0]] - actual) ** 2 - (pred - actual) ** 2
        gain[:, 5] = (gain[:, 5] + gain[:, -1]) / 2
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            part = slice(i * 128, (i + 1) * 128)
            p, m = base.decisions(test[key][1], tables, cuts, seed, part)
            sl = slice(e * 128, (e + 1) * 128)
            valid = h // 128 == e
            idx = h[valid] - 128 * e, b[valid]
            wt = self.weights[:, sl]
            masks = np.stack([self.masks[i][k][sl] for k in direct.WINDOWS]).astype(
                float
            )
            window = masks[:, idx[0], q[valid]]
            size = len(NAMES) - 1
            block = self.blocks.setdefault(key, np.zeros((16, 2, 2, size)))
            sums = self.windows.setdefault(key, np.zeros((6, 2, 2, size)))
            count = self.counts.setdefault(key, np.zeros((16, 6)))
            usage = self.usage.setdefault(key, np.zeros((16, 3)))
            dest = slice(i * 4, i * 4 + 4)
            if j == 0 and seed == 0:
                count[dest] = (masks.sum(2) * wt[0].sum(1)).reshape(6, 4, 32).sum(-1).T
                usage[dest] = wt[1:].reshape(3, 4, -1).sum(-1).T / 16
            g = gain[:, :, valid]
            for u, rate in enumerate(base.RATES):
                mass = prior.mass(p[1], m[1], rate)[idx].T
                mean = np.einsum("rn,rmn->mn", mass, g)
                scores = weighted(mean, wt[:, idx[0], idx[1]])
                sums[:, u, j] += window @ scores.T / 5
                for k in range(4):
                    block[4 * i + k, u, j] += scores[:, idx[0] // 32 == k].sum(1) / (
                        5 * 16 * 64
                    )


def check(study, old):
    blocks, windows = {}, {}
    err = 0.0
    assert tuple(old["methods"]) == pairs.NAMES
    for e, env in enumerate(risk.ENVS):
        for t, name in enumerate(f.SCHEDULES):
            key = env + "/" + name + "/initial"
            count = study.counts[key]
            expected = (
                np.array(old["counts"])[:, t, e * 4 : e * 4 + 4].reshape(16, 6)
                / pairs.stream.REPEATS
            )
            np.testing.assert_array_equal(count, expected)
            ref = np.array(old["blocks"])[e, :, :, t].reshape(16, -1)
            v = study.blocks[key]
            z = study.windows[key] / count.sum(0)[:, None, None, None]
            prior_scores = np.array(old["gains"][env + "/" + name])
            for a, b in [
                (v[..., 12:16], ref[:, None, None, [9, 8, 7, 2]]),
                (z[..., 12:16], prior_scores[:, None, None, [9, 8, 7, 2]]),
                (z[0], v.mean(0)),
            ]:
                err = max(err, float(abs(a - b).max()))
            blocks[key] = np.concatenate(
                [v, np.broadcast_to(ref[:, None, None, :1], (*v.shape[:-1], 1))], -1
            ).tolist()
            windows[key] = np.concatenate(
                [
                    z,
                    np.broadcast_to(
                        prior_scores[:, None, None, :1], (*z.shape[:-1], 1)
                    ),
                ],
                -1,
            ).tolist()
    assert err < 1e-12, err
    return blocks, windows, err


@torch.no_grad()
def run_study(study_type, path):
    assert f.pred.sha(path) == LOCK
    params = f.ROOT / "rtm-autoresearch-5347-factored-fit.json"
    assert f.pred.sha(params) == model.LOCK
    learned = json.loads(params.read_text())
    ref = model.joint.prior_data()
    previous = direct.reference()
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    src = risk.load(False)
    assert (
        learned["train"] == ref["train"] == previous["train"]
        and src[-1] == previous["test"]
    )
    study = study_type(
        model.internal.restore(previous), gates, src, model.restore(learned)
    )
    replay = prior.Study(gates, observer=study.reader)
    prior.partial.report(observer=replay, source=src)
    old = json.loads(path.read_text())
    assert (
        len(replay.seen) == 80
        and study.reader.hashes == old["hashes"]
        and old["test"] == src[-1]
    )
    return study, ref, src[-1], old


def report(path=f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"):
    study, ref, test, old = run_study(Study, path)
    blocks, windows, error = check(study, old)
    summary = prior.summarize(blocks, NAMES)
    assert len(NAMES) == 19
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5352,
        "registration": REG,
        "sources": [LOCK, model.LOCK, direct.LOCK, model.joint.bound.LOCK],
        "hashes": study.reader.hashes,
        "train": ref["train"],
        "test": test,
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "usageMethods": ["hedge", "decay", "persistent"],
        "usage": {k: v.tolist() for k, v in study.usage.items()},
        "blocks": blocks,
        "windows": direct.WINDOWS,
        "gains": windows,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
