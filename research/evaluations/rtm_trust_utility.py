"""R1224. Train-only intervention returns across 41 write strengths."""

import numpy as np
import rtm_trust_stable as stable
import rtm_trust_surface as surf
import torch

plan, b, root, digest = surf.plan, surf.b, surf.root, surf.digest
PATH = root / "rtm-autoresearch-1224-utility.json.gz"
STABLE = "e5fda50efc2a112cecb051d8fd57710cdc38d9c302dcabc1d6bbbce180c23220"
GRID = np.arange(-20, 21) / 200


def returns(args, h, price, archive, y):
    schedule, z, _ = plan.policy.trace(
        *args, h, set(), archive.__getitem__, "active", price
    )
    x = plan.price.data.encode(z[None], plan.price.data.freq.cumulative(h[0]))[0, 31]
    # Rebuild the prefix alone to ensure no later check affects the feature.
    first, prior, rows, error = args
    prefix = plan.policy.age.filter_age(
        first, prior, rows[:32], schedule, error, h[None]
    )[0]
    np.testing.assert_allclose(prefix, z[:32], rtol=0, atol=1e-10)
    curves = surf.expand(args, h, price["active"], schedule, archive)
    surf.audit(curves)
    (neutral,) = [c["curve"] for c in curves if c["steps"] == list(schedule)]
    target = y[32:]
    base = ((z[32:, :, 1].sum(1) - target) ** 2).sum()
    both, read = [], []
    for s in GRID:
        used, post, _ = plan.policy.trace(
            *args,
            surf.test.tilt(h, s),
            set(schedule),
            archive.__getitem__,
            "active",
            price,
            fixed_before=32,
            verify=False,
        )
        pred = post[32:, :, 1].sum(1)
        surf.verify(curves, s, list(used), pred)
        fixed = surf.predict(neutral, 16 * s)
        both.append(float((base - ((pred - target) ** 2).sum()) / 64))
        read.append(float((base - ((fixed - target) ** 2).sum()) / 64))
    assert abs(both[20]) + abs(read[20]) < 1e-12
    both[20] = read[20] = 0.0
    return x, both, read


def prepare():
    train, key = stable.opp.run.published()
    extra = b.fresh.read(stable.PATH)
    assert digest(extra) == STABLE and extra["source"] == key
    data = plan.price.data
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == surf.test.internal.direct.SOURCE and doc["training"] == key
    ref = b.fresh.read(surf.baseline.trial.data.PATH)
    assert digest(ref) == surf.baseline.trial.gpu.DIGEST and set(ref["held"]) == {"x"}
    costs = b.fresh.read(plan.price.PATH)
    assert digest(costs) == plan.PRICES and costs["training"] == key
    price = {"active": np.asarray(costs["prices"]["active"])}
    _, phase, source = data.source.prior.teacher.pairing()
    assert key == source
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    x = np.empty((128, 16))
    both = np.empty((128, 41))
    read = np.empty_like(both)
    y = np.asarray(doc["train"]["y"])
    assert y.shape == (128, 64)
    seen = set()
    for i, v in enumerate(stable.opp.twins.VERSIONS):
        h = data.schedule(phase, i % 4)
        assert digest(h.tolist()) == doc["folds"][i]["schedule"]
        record = train["entries"][str(v)]
        with stable.opp.twins.active(v):
            for j, (g, args, ledger) in enumerate(
                plan.price.paths(weights, record, i, 2)
            ):
                idx = (j // 8) * 64 + 8 * i + j % 8
                assert idx not in seen and g // 16 == j // 8
                seen.add(idx)
                path = extra["paths"][str(v)][str(g)]
                archive = dict(zip(path["steps"], path["replies"], strict=True))
                assert len(archive) == 32 and all(
                    archive[t] == r for t, r in ledger.items()
                )
                first, prior, rows, error = args
                original = plan.policy.age.filter_age(
                    first, prior, rows, ledger, error, h[3:]
                )[0]
                np.testing.assert_allclose(
                    original,
                    (2 * np.asarray(doc["train"]["x"][idx])[:, 8:]).reshape(64, 4, 2),
                    atol=1e-10,
                    rtol=0,
                )
                x[idx], both[idx], read[idx] = returns(
                    args, h[3], price, archive, y[idx]
                )
        print(v, flush=True)
    assert len(seen) == 128
    for value in (x, both, read):
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value[64:96], value[96:], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(y[64:96], y[96:])
    rng = np.random.default_rng(122501)
    order = np.stack([rng.permutation(128) for _ in range(16)]).reshape(64, 32)
    slot = surf.baseline.trial.data.ORDER.index(("active", 32))
    held = np.asarray(ref["held"]["x"])[:, slot]
    return {
        "run": 1224,
        "stable": STABLE,
        "training": key,
        "grid": GRID.tolist(),
        "bridges": doc["bridges"],
        "held": {"x": held.tolist()},
        "train": {
            "x": x.tolist(),
            "both": both.tolist(),
            "read": read.tolist(),
            "order": order.tolist(),
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
