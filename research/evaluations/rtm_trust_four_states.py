"""R1460. Joint linkage posteriors from four filters using the same observed prefix."""

from time import perf_counter

import numpy as np
import rtm_trust_symmetry_fit as parent
import torch

p = parent.symmetry.panel
b, digest, trial = parent.b, parent.digest, parent.trial
PATH = trial.root / "rtm-autoresearch-1460-four.json.gz"


def normalize(scores):
    mass = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return mass / mass.sum(-1, keepdims=True)


def combine(z, increments):
    assert z >= 0 and increments.shape[-1] == 4 and np.isfinite(increments).all()
    start = np.array([0, 0, 0, np.log(z) if z > 0 else -np.inf])
    return normalize(start + np.cumsum(increments, axis=0))


def marginal(w, prob, k):
    on = [k, 3]
    off = [0, 3 - k]

    def mixture(ids):
        mass = w[:, ids]
        return (mass * prob[:, ids]).sum(1) / mass.sum(1)

    return mixture(on), mixture(off), w[:, on].sum(1)


def solve(weights, s, pair, j, h):
    steps = [i for i, r in enumerate(s["rows"]) if "degraded" in r]
    init, inputs, ledger = p.select.budget.history.initialize(
        weights, s, {(s["split"], s["group"]): pair}, 0, j, False, steps
    )
    assert len(ledger) == 8
    _, prior, rows, checks, error, clock = p.blind.replay(init, inputs[2], ledger, h)
    u, v = [weights.posterior([pair[i]])[0].numpy() for i in (j, 1 - j)]
    base = weights.prior.numpy()
    product = u * v / base
    z = float(product.sum())
    start = [base, u, v, product / z if z else base]

    def run(n):
        outcomes = []
        logs = []
        for dist in start:
            curve, log = p.blind.apply(
                dist,
                prior,
                rows[:n],
                {i: v for i, v in checks.items() if i < n},
                error,
                clock,
            )
            outcomes.append(curve[:, :, 1].sum(1))
            logs.append(log)
        return combine(z, np.stack(logs, -1)), np.stack(outcomes, -1)

    mass, prob = run(64)
    short, partial = run(32)
    drift = max(abs(mass[:32] - short).max(), abs(prob[:32] - partial).max())
    assert (
        np.isfinite(mass).all()
        and np.min(mass) > -1e-12
        and np.max(abs(mass.sum(-1) - 1)) <= 1e-12
    )
    assert prob.min() >= -1e-10 and prob.max() <= 1 + 1e-10
    return mass, prob.clip(0, 1), z, float(drift)


def train_pairs(i, data):
    select = p.select
    pairs = select.budget.history.replay.checks.replay.pair.PAIRS
    n = 0
    for v in select.training.replay.pilot.study.RUNS[:2]:
        select.provider.select_fixture(v)
        scopes = data["groups"][str(v)]
        rec = {
            (s["split"], s["group"]): select.provider.calibration_masks(
                s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
            )
            for s in scopes
        }
        for s in scopes:
            g, split = s["group"], s["split"]
            a, c = pairs[(n + i) % 4]
            pair = [rec[split, (g + 3 * a) % 8][0], rec[split, (g + 5 * c) % 8][1]]
            yield s, pair, (n // 4 + i) % 2
            n += 1
    assert n == 32


def held_pairs(v, data):
    for _, s, origins, j in p.assigned(v, data):
        pair = []
        for n, r in enumerate(origins):
            events = r["events"] + [r["donor"]]
            pair.append(
                p.fresh.provider.calibration_masks(
                    r["meta"], events, r["split"], r["group"]
                )[n]
            )
        yield s, pair, j


def reference(entry):
    pred = entry["predictions"]
    return [np.asarray(pred[k]) for k in ("force", "ignore")] + [
        np.array(entry["odds"])
    ]


def collect(training, weights, h):
    start = perf_counter()
    if training:
        source = b.fresh.read(p.blind.tx.trial.PATH)
        old = b.fresh.read(p.blind.PATH)
        assert digest(source) == p.blind.LOCK and digest(old) == p.source.TRAIN
        refs = [
            [np.asarray(old["predictions"][k]) for k in ("force", "ignore")]
            + [np.cumsum(old["delta"], axis=-1)]
        ]
    else:
        source = b.fresh.read(p.OBS)
        assert digest(source) == b.fresh.read(p.DIRECT)["observations"]
        refs = [
            list(map(np.stack, zip(*[reference(e) for e in items], strict=True)))
            for items in parent.inputs()
        ]
    rows = []
    for i, item in enumerate(source["entries"]):
        v = item["version"]
        with (p.blind.tx.trial.fresh if training else p.fresh).active(v):
            pairs = (
                train_pairs(i, item["data"])
                if training
                else held_pairs(v, item["data"])
            )
            rows.extend(solve(weights, s, pair, j, h) for s, pair, j in pairs)
        print(v, len(rows), flush=True)
    w, prob, z, drift = map(np.stack, zip(*rows, strict=True))
    assert w.shape == prob.shape == (256, 64, 4)
    allp = (w * prob).sum(-1)
    errors = [float(drift.max())]
    for k, (a, c, d) in enumerate(refs, 1):
        link = np.log((1 + z[:, None]) / 2) + d.reshape(256, 64)
        q = np.exp(-np.logaddexp(0.0, -link))
        a, c = a.reshape(256, 64), c.reshape(256, 64)
        expected = (a, c, q, c + q * (a - c))
        actual = (*marginal(w.reshape(-1, 4), prob.reshape(-1, 4), k), allp)
        errors.extend(
            float(np.max(abs(f.ravel() - g.ravel())))
            for f, g in zip(actual, expected, strict=True)
        )
    print("errors", errors, flush=True)
    assert max(errors) <= 1e-9
    dep = w[..., 3] - (w[..., 1] + w[..., 3]) * (w[..., 2] + w[..., 3])
    return {
        "source": digest(source),
        "mass": w.tolist(),
        "forecast": prob.tolist(),
        "z": z.tolist(),
        "errors": errors,
        "meanAbs": float(abs(dep).mean()),
        "quantiles": np.quantile(dep, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "zeroBoth": int((z == 0).sum()),
        "seconds": perf_counter() - start,
    }


def run():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h = p.plan.panel.source.learn()[0][3:4]
    return {
        "run": 1460,
        "train": collect(True, weights, h),
        "held": collect(False, weights, h),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    result = run()
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(digest(result))
    for key in ("train", "held"):
        print(
            key,
            {
                k: v
                for k, v in result[key].items()
                if k not in ("z", "mass", "forecast")
            },
        )
