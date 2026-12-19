"""R975. Fit cause weights directly to signed historical outcomes."""

import numpy as np
import rtm_retention_balanced_score as older
import torch

balanced = older.balanced
model, plan, b, trial = balanced.model, balanced.plan, balanced.b, balanced.trial
path = trial.root / "rtm-autoresearch-975-forecasts.json.gz"


def training():
    archive = b.fresh.read(balanced.path)
    assert trial.trial.digest(archive) == older.DIGEST
    run = plan.run
    doc, key = run.published()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    sets = [[], []]
    labels = [[], []]
    for i, v in enumerate(run.versions):
        item = doc["entries"][str(v)]
        y, _, _ = run.signed.decode(
            v, item, b.fresh.read(run.target(v)), key, run.twins.active
        )
        with run.twins.active(v):
            for j, inputs in enumerate(
                plan.select.initial_states(weights, item, i, [True] * 32, 2)
            ):
                if not item["matched"][j]:
                    continue
                _, joint = plan.lane(*inputs)
                np.testing.assert_allclose(
                    joint[:, :, 1].sum(-1), item["cells"][j]["all"], atol=1e-10, rtol=0
                )
                sets[j // 16].append(joint)
                labels[j // 16].append(y[j])
        print(v, flush=True)
    np.testing.assert_array_equal(labels[1][:32], labels[1][32:])
    x, y = np.concatenate(sets), np.concatenate(labels)
    assert x.shape == (128, 64, 3, 2) and y.shape == (128, 64)
    np.testing.assert_array_equal(x.sum(-1), archive["training"]["mass"])
    return torch.from_numpy(x), torch.from_numpy(y)


def fit(joint, y, kind):
    x = model.features(joint.sum(-1), kind)
    w = torch.zeros(9, 2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.03)
    trace = []
    for _ in range(256):
        raw = joint * model.adjust(x, w)[..., None]
        p = raw[..., 1].sum(-1) / raw.sum((-2, -1))
        loss = (p - y).square().mean() + 0.001 * w.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trace.append(float(loss.detach()))
    assert np.isfinite(trace).all() and w.isfinite().all()
    return w.detach(), {"loss": trace, "matrix": w.detach().tolist(), "excluded": 0}


if __name__ == "__main__":
    torch.set_num_threads(1)
    balanced.prepare(975, path, training, fit, older.DIGEST)
