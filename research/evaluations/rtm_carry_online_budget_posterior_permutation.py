"""R4425-4436. Shared permutations and joint donor-recipient deletion."""

import argparse
import itertools
import json

import numpy as np
import rtm_carry_online_budget_posterior_projected_score as prior
import torch

swap = prior.swap
study = prior.study
score = prior.score
ROOT = study.ROOT
REGISTER = "911c068cccb1224652cc50bafb0b42c128014976"
PARTS = ("all", "change", "matchedReturn", "returnedFault")
RUNS = (4352, 4388, 4424)
SEED = 443601
DRAWS = 20000


def center(a):
    return (
        a
        - a.mean(0, keepdims=True)
        - a.mean(1, keepdims=True)
        + a.mean((0, 1), keepdims=True)
    )


def effect(a):
    return a.trace(axis1=0, axis2=1) - a.sum(0).mean(0)


def variance(a):
    return (center(a) ** 2).sum((0, 1)) / max(1, len(a) - 1)


def delete(a):
    # Remove both row and column, changing the donors' denominator as well.
    diag = np.moveaxis(a.diagonal(axis1=0, axis2=1), -1, 0)
    total = a.sum((0, 1)) - a.sum(0) - a.sum(1) + diag
    return diag.sum(0) - diag - total / max(1, len(a) - 1)


def fixture():
    rng = np.random.default_rng(443602)
    for n in range(1, 8):
        a = rng.normal(size=(n, n, 4))
        vals = np.stack(
            [
                a[np.arange(n), list(order)].sum(0)
                for order in itertools.permutations(range(n))
            ]
        )
        np.testing.assert_allclose(variance(a), vals.var(0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            effect(a), vals[0] - vals.mean(0), atol=1e-12, rtol=0
        )
        for i, z in enumerate(delete(a)):
            keep = np.arange(n) != i
            ref = effect(a[keep][:, keep]) if n > 1 else 0
            np.testing.assert_allclose(z, ref, atol=1e-12, rtol=0)


def inputs(check):
    assert study.sha(prior.EXCHANGE) == prior.EXCHANGE_LOCK
    ref = json.loads(prior.EXCHANGE.read_text())["arms"]
    paths = []
    for run, name in swap.SOURCES.items():
        src = ROOT / f"rtm-autoresearch-{run}-{name}.json"
        assert study.sha(src) == ref[str(run)]["source"]
        paths.append(swap.rates(run, json.loads(src.read_text())))
    if check:
        ref["4424"] = ref["4388"]
        paths.append(paths[1])
    else:
        src = ROOT / "rtm-autoresearch-4424-posterior-projected.json"
        doc = json.loads(src.read_text())
        assert doc["registration"] == prior.train.REGISTER
        ref["4424"] = {**doc["assignment"], "source": study.sha(src)}
        values = []
        for seed, lock in zip(prior.dual.train.SEEDS, doc["weights"], strict=True):
            path = prior.train.output(seed)
            assert study.sha(path) == lock
            with np.load(path) as z:
                values.append(-np.tanh(z["scores"][:2].clip(max=0)))
        paths.append(np.stack(values))
    return ref, np.stack(paths)


def contrasts(a):
    return np.stack([a[..., 0], a[..., 0] - a[..., 1]], -1)


def blocks(panel, i, features, rates, meta):
    n, p, q, w, y, v, *_ = panel
    run, lock = score.factor.alignment.SOURCES[i]
    path = ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert study.sha(path) == lock
    with np.load(path) as z:
        start = z["steps"][:, 5] + 2
        np.testing.assert_array_equal(z["steps"][:, 6], v)
    valid = v > start
    np.testing.assert_array_equal(features[f"{n}_refresh_use"], valid)
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)
    last = first.copy()
    last[:, valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)
    late = valid[:, None] & (np.arange(64) >= v[:, None])
    masks = np.stack([meta[2][k] for k in PARTS], -1)
    counts = masks.sum(1)
    ab, ba = score.study.cross_predictions(i)
    matrices = []
    for t in range(2):
        x = ab[t] - q[t]
        r = ba[t] - q[t]
        f = p[t] - ba[t] - x
        e = 2 * (y[:, None, :] - q[t])
        basis = np.stack(
            [
                e * x,
                e * r,
                e * f,
                -x * x,
                -r * r,
                -f * f,
                -2 * x * r,
                -2 * x * f,
                -2 * r * f,
            ],
            -1,
        )
        assert not np.where(
            (np.arange(64) < start[:, None])[:, None, :, None], basis, 0.0
        ).any()
        left = []
        right = []
        for stage, index in enumerate((first[t], last[t])):
            # Sum losses within the recipient before multiplying by the donor moments.
            selected = masks & (late == stage)[..., None]
            weighted = np.einsum("hpkb,hks,hp->hspb", basis, selected, w[t])
            left.append(weighted)
            a, b = np.moveaxis(rates[:, :, :, index], -1, 0)
            c = a * b
            moments = np.stack(
                [a, b, c, a * a, b * b, c * c, a * b, a * c, b * c], -1
            ).mean(1)
            right.append(moments.transpose(2, 0, 1, 3, 4))
        matrices.append(
            (
                np.stack(left, axis=2).reshape(256, 4, -1),
                np.stack(right, axis=3).reshape(256, 3, 2, -1),
            )
        )
    for env in range(2):
        base = 128 * env
        group = []
        for j in range(4):
            ids = base + j * 32 + np.arange(32)
            for flag in (0, 1):
                h = ids[valid[ids] == flag]
                if not len(h):
                    continue
                values = []
                for x, z in matrices:
                    raw = x[h].reshape(len(h) * 4, -1) @ z[h].reshape(len(h) * 6, -1).T
                    values.append(raw.reshape(len(h), 4, len(h), 3, 2).swapaxes(1, 2))
                group.append((h - base, np.stack(values, axis=2)))
        yield env, counts[base : base + 128], group


def test_block(group, counts, expected, rng):
    den = counts.sum(0)
    assert (den - counts > 0).all()
    np.testing.assert_array_equal(
        np.sort(np.concatenate([h for h, _ in group])), np.arange(128)
    )
    observed = sum(effect(a) for h, a in group)
    normalized = observed / den[None, :, None, None]
    error = float(abs(normalized - expected).max())
    assert error < 2e-15, error
    omitted = np.zeros((128, *observed.shape))
    sim = np.zeros((DRAWS, 4, 3, 2))
    var = np.zeros_like(sim[0])
    for h, a in group:
        omitted[h] = (observed - effect(a) + delete(a)) / (den - counts[h])[
            :, None, :, None, None
        ]
        # The two schedules share one exact history permutation.
        pooled = contrasts(a.sum(2)) / den[:, None, None] / 12
        var += variance(pooled)
        z = center(pooled)
        row = np.arange(len(h))
        for lo in range(0, DRAWS, 500):
            order = rng.random((500, len(h))).argsort(1)
            sim[lo : lo + 500] += z[row, order].sum(1)
    base = contrasts(normalized).sum(0) / 12
    change = contrasts(omitted).sum(1) / 12 - base
    return base, change, sim, var, error


def report(check):
    ref, rates = inputs(check)
    features = swap.train.prior.base.prior.prepare()[2]
    rng = np.random.default_rng(SEED)
    outcomes = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == score.factor.RUNS[i] == meta[0]
        for j, counts, group in blocks(panel, i, features, rates, meta):
            env = ("usual", "shifted")[j]
            expected = np.array(
                [
                    [
                        [ref[str(run)]["rows"][f"{n}/{env}/{s}/{part}"] for run in RUNS]
                        for part in PARTS
                    ]
                    for s in score.factor.seal.SCHEDULES
                ]
            )[..., 3]
            outcomes.append(test_block(group, counts, expected, rng))
    points, changes, draws, variances, errors = zip(*outcomes, strict=True)
    point = sum(points)
    omitted = point + np.concatenate(changes)
    sd = np.sqrt(sum(variances))
    sample = sum(draws)
    assert omitted.shape == (768, 4, 3, 2) and sample.shape == (DRAWS, 4, 3, 2)
    ratio = sample.std(0) / sd
    records = {}
    for (p, r, m), value in np.ndenumerate(point):
        z = omitted[:, p, r, m]
        lo = int(z.argmin())
        hi = int(z.argmax())
        tail = int((sample[:, p, r, m] >= value).sum())
        pv = (1 + tail) / (DRAWS + 1)
        records[f"{RUNS[r]}/{PARTS[p]}/{('internal', 'difference')[m]}"] = {
            "point": float(value),
            "min": float(z[lo]),
            "max": float(z[hi]),
            "minAt": [score.factor.RUNS[lo // 256], lo % 256],
            "maxAt": [score.factor.RUNS[hi // 256], hi % 256],
            "nonpositive": int((z <= 0).sum()),
            "sd": float(sd[p, r, m]),
            "count": tail,
            "p": pv,
            "adjusted": min(1.0, 24 * pv),
            "positiveStable": bool(value > 0 and z.min() > 0 and pv * 24 <= 0.05),
        }
    stable = [
        f"{run}/{part}"
        for run in RUNS
        for part in PARTS
        if all(
            records[f"{run}/{part}/{name}"]["positiveStable"]
            for name in ("internal", "difference")
        )
    ]
    return {
        "run": 4436,
        "registration": REGISTER,
        "draws": DRAWS,
        "seed": SEED,
        "records": records,
        "stable": stable,
        "sources": {k: v["source"] for k, v in ref.items()},
        "maxError": max(errors),
        "sdRatioRange": [float(ratio.min()), float(ratio.max())],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixture()
    doc = report(check)
    if check:
        print("R4388 duplicate fixture", doc["maxError"], doc["sdRatioRange"])
    else:
        print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False))
