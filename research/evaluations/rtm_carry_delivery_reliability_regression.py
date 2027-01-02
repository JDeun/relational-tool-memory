"""R2025. Fold-selected direct residual control constrained to conditional tool values."""

import numpy as np
import rtm_carry_delivery_reliability_retention as study
import rtm_carry_delivery_replay_ridge as ridge
import torch

model = study.model
PATH = model.PATH.with_name("rtm-autoresearch-2025-reliability-regression.npz")


def project(state, score, keep, limited=False):
    z, a, b = state.unbind(-1)
    if limited:
        left = model_bound(z, a, b, -1)
        right = model_bound(z, a, b, 1)
    else:
        left, right = a, b
    p = (keep + score).clamp(torch.minimum(left, right), torch.maximum(left, right))
    return torch.where((score == 0) | (a == b), keep, p)


def model_bound(z, a, b, value):
    u = z * np.exp(value)
    return a + u / (1 - z + u) * (b - a)


def stats(batch, y, weight):
    x, _, keep, valid = batch
    f = ridge.features(x[valid].numpy())
    w = weight[None, :, None].expand_as(valid)[valid].numpy()
    target = (y[:, None, :] - keep)[valid].numpy()
    scaled = f.T * w
    return scaled @ f, scaled @ target


def predict(batch, coef):
    x, state, keep, valid = batch
    score = torch.zeros((len(coef), *keep.shape), dtype=keep.dtype)
    score[:, valid] = torch.from_numpy(
        np.asarray(coef) @ ridge.features(x[valid].numpy()).T
    )
    pred = project(state, score, keep)
    assert (pred[:, ~valid] == keep[~valid]).all()
    return score.numpy(), pred.numpy()


def prepare():
    batch, held, y, weight, _ = model.inputs()
    groups = [slice(i, i + 32) for i in range(0, 128, 32)]
    folds = [tuple(a[g] for a in batch) for g in groups]
    stats_by_group = [
        stats(b, y[g], weight) for b, g in zip(folds, groups, strict=True)
    ]
    gram, rhs = map(np.stack, zip(*stats_by_group, strict=True))
    cost = []
    for i, (b, g) in enumerate(zip(folds, groups, strict=True)):
        take = np.arange(4) != i
        coefs = [
            ridge.fit(gram[take].sum(0), rhs[take].sum(0), lam) for lam in ridge.GRID
        ]
        _, p = predict(b, coefs)
        squared = (p - y[g].numpy()[:, None, :]) ** 2
        cost.append(np.einsum("khpt,p->k", squared, weight.numpy()) / (32 * 64))
    cost = np.stack(cost)
    lam = ridge.GRID[cost.mean(0).argmin()]
    coef = ridge.fit(gram.sum(0), rhs.sum(0), lam)
    scores, p = predict(held, [coef])
    return {
        "source": np.array(model.LOCK),
        "cost": cost,
        "grid": ridge.GRID,
        "strength": np.array(lam),
        "weight": coef,
        "scores": scores[0],
        "forecast": p[0],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    model.source.data.data.save(PATH, doc)
    print(doc["strength"], doc["cost"].mean(0))
