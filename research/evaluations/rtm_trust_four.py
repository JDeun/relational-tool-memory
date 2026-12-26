"""R1240. Four-way likelihoods for training only, with observation-only test rows."""

import numpy as np
import rtm_trust_status as status
import rtm_trust_utility as parent
import rtm_trust_utility_fit as fit
import torch

plan, b, root, digest = parent.plan, parent.b, parent.root, parent.digest
stable, STABLE, surf = parent.stable, parent.STABLE, parent.surf
PATH = root / "rtm-autoresearch-1240-inputs.json.gz"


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
    prior_inputs = b.fresh.read(parent.PATH)
    assert digest(prior_inputs) == fit.DIGEST
    x = np.empty((128, 3, 16))
    likelihood = np.empty((128, 3, 16, 4, 2))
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
                used, z, _ = plan.policy.trace(
                    *args, h[3], set(), archive.__getitem__, "active", price
                )
                refpath = {
                    "steps": list(used),
                    "replies": list(used.values()),
                    "joint": z,
                }
                features = data.encode(z[None], data.freq.cumulative(h[3, 0]))[0]
                for k, cut in enumerate(status.CUTS):
                    x[idx, k] = features[cut - 1]
                    likelihood[idx, k] = status.propagate(args, h[3], refpath, cut).sum(
                        2
                    )
        print(v, flush=True)
    assert len(seen) == 128
    np.testing.assert_array_equal(x[:, 1], prior_inputs["train"]["x"])
    for value in (x, likelihood):
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value[64:96], value[96:], rtol=0, atol=1e-12)
    slots = [
        surf.baseline.trial.data.ORDER.index(("active", cut)) for cut in status.CUTS
    ]
    held = np.asarray(ref["held"]["x"])[:, slots]
    np.testing.assert_array_equal(held[:, 1], prior_inputs["held"]["x"])
    rng = np.random.default_rng(124001)
    order = np.stack([rng.permutation(384) for _ in range(4)]).reshape(192, 8)
    return {
        "run": 1240,
        "parent": fit.DIGEST,
        "bridges": doc["bridges"],
        "held": {"x": held.reshape(384, 16).tolist()},
        "train": {
            "x": x.reshape(384, 16).tolist(),
            "mass": likelihood.reshape(384, 16, 4, 2).tolist(),
            "y": y[:, 16:].reshape(384, 16).tolist(),
            "order": order.tolist(),
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
