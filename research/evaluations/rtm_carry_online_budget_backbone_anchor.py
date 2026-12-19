"""R5290. Pair all four backbone and weight combinations on the same histories."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_paired_anchor as anchor
import rtm_carry_online_budget_routed_transfer as routed
import torch

REG = "facbfbda5f637966d5537301f0bdf181de5bc6f6"
risk = anchor.risk
f = risk.f
SEEDS = (529001, 529002)
NAMES = (*anchor.NAMES, "bilinear")
ARMS = (*risk.ARMS, "Gemma4388", "Gemma4476")
QBASE = f.ROOT / "rtm-autoresearch-5282-paired-anchor.json"
QLIN = f.ROOT / "rtm-autoresearch-5286-paired-bilinear.json"
LOCKS = (
    "c5b43d4a20787a18dec6d4dea645b5923f80192ddcb26be2647b5899e81721eb",
    "89738f3455ead13252e6f1a8c0f3beb6321a180360bbd5bdeb590313afda3a0d",
    "3cb39fbc278251b379ee0b62b7527d498cbae743ad031c3e773b3ba1c61c6b59",
    "4b5b3e7c5c2c6dbc6af356b1f1555ada8f52a78d61729fc95cf6fe77a20ea7fb",
)


def gemma():
    data, index = routed.build()
    with np.load(risk.transfer.INPUT) as prior:
        np.testing.assert_array_equal(prior["x"], data["x"])
    out = []
    for module in (risk.transfer, routed):
        actual, _ = module.verify()
        with np.load(module.RESULT) as archive:
            z = archive["scores"][..., f.pred.dual.SLOTS]
            assert not z[:, 1].any()
            # Internal, frozen off, and same-weight bilinear signals.
            raw = [np.stack([z[:, :, j] for j in ix]) for ix in index]
            for i, block in enumerate(raw):
                np.testing.assert_array_equal(block[:, :, 0], actual[i])
            out.append(raw)
    return out


def proposals(doc, t, prob, values, weights, q, g, j):
    modes = ("internal", "direct", "off", "linearized")
    a = risk.repair.MODELS[j]
    slots = f.fit.data.METHODS
    assert tuple(slots[:4]) == ("internal", "direct", "relationOff", "linearized")
    signals = np.stack([g[:, :, 0], q[:, j, :, 1], g[:, :, 1], g[:, :, 2]], axis=2)
    assert not signals[:, :, 2].any()
    np.testing.assert_array_equal(signals[0, :, 1], doc["signals"][a, :, 1])
    _, cuts, logits = weights[a, "internal"]
    params = {}
    for b in range(3):
        for mode in modes:
            params[b, mode] = (
                ("linearized", cuts, logits)
                if mode == "linearized"
                else weights[a, mode]
            )
    with patch.multiple(f, LEARNED=modes, METHODS=(*modes, "first", "F", "odds")):
        for step in f.changes({**doc, "signals": signals}, t, prob, values, params):
            np.testing.assert_array_equal(
                step[:, 2], np.broadcast_to(step[0, 2], step[:, 2].shape)
            )
            yield step[:, :4] + doc["one"][t]


def combine(stack, raw):
    main = anchor.forecasts(stack, raw[:, :2])
    off, linear = risk.residual.apply(np.stack([stack[3]] * 2), raw[:, 2:])[0]
    np.testing.assert_allclose(off, stack[3], atol=1e-14, rtol=0)
    return np.concatenate((main, np.stack([linear, linear])[:, None]), axis=1)


def gemma_scores(data):
    assert f.pred.sha(anchor.BASE) == anchor.LOCK
    ref = json.loads(anchor.BASE.read_text())
    models = anchor.restore(ref)
    source = risk.load(False)
    assert ref["test"] == source[-1] and ref["reads"][1] == f.pred.sha(
        risk.transfer.QWEN
    )
    rows = [{} for _ in range(4)]
    jack = np.empty((4, 2, 128, 2, 2, 8))
    hashes = []
    for i, t, name, doc, (y, masks), reads, obs in risk.panels(False, source):
        if t == 0:
            prob, _ = f.inputs(i, doc)
            values = f.duration.verify(i)
            weights = f.coefficients(i)
        one = doc["one"][t]
        w = doc["prob"][t]
        gain = np.zeros((2, len(NAMES), *one.shape))
        iterator = risk.predictions(models, one, reads, obs)
        for j in range(2):
            for seed, raw in enumerate(
                proposals(doc, t, prob[t], values, weights, reads, data[j][i], j)
            ):
                a, k, stack = next(iterator)
                assert (a, k) == (j, seed)
                assert f.raw.digest(stack) == ref["predictions"][len(hashes)]
                pair = combine(stack, raw)
                hashes.append(f.raw.digest(pair))
                gain[j] += anchor.score(y[:, None], one, pair) / 5
            assert seed == 4
        assert next(iterator, None) is None and not gain[:, 5].any()
        for e, env in enumerate(risk.ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            total = (gain[:, :, sl] * w[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                rows[i][f"{env}/{name}/{part}"] = total[:, :, mask[sl]].mean(-1)
            for h in range(0, 128, 32):
                block = slice(128 * e + h, 128 * e + h + 32)
                v = gain[:, :, block].mean(-1)
                diff = (v[:, :1] - v[:, 1:]).reshape(16, 32, 9)
                err = doc["error"][t, block]
                s = risk.inc.s.score
                pseudo = s.joint.group(err, diff, w[block]).T
                np.testing.assert_allclose(
                    pseudo, s.checks.pairs(err, diff), atol=2e-14, rtol=0
                )
                jack[i, e, h : h + 32, t] = pseudo.reshape(32, 2, 8)
        print("gemma", i, t, file=sys.stderr, flush=True)
    assert len(hashes) == 80
    avg = {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}
    return avg, jack, hashes


def bands(data, draws=20000):
    assert data.shape == (4, 2, 128, 2, 4, 8)
    points = []
    samples = []
    for e, seed in enumerate(SEEDS):
        x = data[:, e].reshape(512, -1)
        weights = np.random.default_rng(seed).multinomial(
            32, [1 / 32] * 32, (draws, 16)
        )
        points.append(x.mean(0).reshape(2, 4, 8))
        samples.append((weights.reshape(draws, 512) @ x / 512).reshape(draws, 2, 4, 8))
    point = np.concatenate(points)
    sim = np.concatenate(samples, axis=1)
    mu = np.concatenate([point, point.mean(0, keepdims=True)])
    sim = np.concatenate([sim, sim.mean(1, keepdims=True)], axis=1)
    assert mu.size == 160
    se = sim.std(axis=0, ddof=1)
    valid = (se > 0) & (np.ptp(sim, axis=0) > 0)
    z = np.divide(abs(sim - mu), se, out=np.zeros_like(sim), where=valid)
    c = float(np.quantile(z.max((1, 2, 3)), 0.95, method="higher"))
    return mu, se, valid, c


def report():
    files = (QBASE, QLIN, risk.transfer.RESULT, routed.RESULT)
    assert tuple(f.pred.sha(file) for file in files) == LOCKS
    base, lin = [json.loads(path.read_text()) for path in files[:2]]
    assert lin["anchor"] == LOCKS[0] and base["source"] == lin["source"] == anchor.LOCK
    avg, g, hashes = gemma_scores(gemma())
    q = np.concatenate(
        [np.asarray(base["jack"]), np.asarray(lin["jack"])[..., 1:2]], axis=-1
    )
    same = [0, 1, 3, 4, 5, 6, 7]
    np.testing.assert_allclose(
        q[..., :7][..., [0, 2, 3, 4, 5, 6]],
        np.asarray(lin["jack"])[..., [0, 2, 3, 4, 5, 6]],
        rtol=0,
        atol=1e-12,
    )
    for k, v in avg.items():
        r = np.array(base["means"][k])
        l = np.array(lin["means"][k])
        np.testing.assert_allclose(l[:, same], r[:, same], rtol=0, atol=1e-12)
        qrow = np.column_stack([r, l[:, 2]])
        controls = [1, 2, 4, 5, 6, 7]
        np.testing.assert_allclose(v[:, controls], r[:, controls], rtol=0, atol=1e-12)
        avg[k] = np.concatenate([qrow, v])
    data = np.concatenate([q, g], axis=4)
    # Common controls have identical paired differences relative to the anchor.
    for idx in (1, 3, 4, 5, 6):
        np.testing.assert_allclose(
            q[..., idx] - q[..., 0], g[..., idx] - g[..., 0], atol=1e-12, rtol=0
        )
    mu, se, valid, c = bands(data)
    keys = [f"{e}/{s}/all" for e in risk.ENVS for s in f.SCHEDULES]
    results = {}
    decisions = {}
    for j, arm in enumerate(ARMS):
        for i, k in enumerate([*keys, "pooled"]):
            if i < 4:
                np.testing.assert_allclose(
                    mu[i, j], avg[k][j, 0] - avg[k][j, 1:], atol=1e-12, rtol=0
                )
            results.setdefault(k, {})[arm] = {
                m: {
                    "estimate": float(u),
                    "lo": float(u - c * v) if ok else None,
                    "hi": float(u + c * v) if ok else None,
                }
                for m, u, v, ok in zip(
                    NAMES[1:], mu[i, j], se[i, j], valid[i, j], strict=True
                )
            }
        assert len(avg) == 24
        lost = [k for k, v in avg.items() if k not in keys and v[j, 0] < -1e-14]
        n = int((valid[:4, j] & (mu[:4, j] > c * se[:4, j])).sum())
        decisions[arm] = {"bounds": n, "losses": lost, "pass": n == 32 and not lost}
    return {
        "run": 5290,
        "registration": REG,
        "exploratory": True,
        "sources": LOCKS,
        "seeds": SEEDS,
        "draws": 20000,
        "arms": ARMS,
        "methods": NAMES,
        "predictions": hashes,
        "means": {k: v.tolist() for k, v in avg.items()},
        "jack": data.tolist(),
        "results": results,
        "decisions": decisions,
        "critical": c,
        "valid": int(valid.sum()),
        "transfer": [
            all(decisions[ARMS[i]]["pass"] for i in (j, j + 2)) for j in range(2)
        ],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
