"""Shared training schedule and cause rotation for R911 direct and internal readouts."""

import rtm_pair_write_train as train
import torch

BATCH = train.BATCH


def inputs(data, device):
    current = torch.tensor(
        [s["x"] for s in data], device=device, dtype=torch.float32
    ).reshape(-1, 64, 3, 2)
    assert current.min() >= 0
    torch.testing.assert_close(
        current.sum((-1, -2)), torch.ones_like(current[..., 0, 0]), atol=2e-7, rtol=0
    )
    if any("before" in row for row in data):
        # R982: retain the same target, with only the current observations masked.
        prior = torch.tensor(
            [row["before"] for row in data], device=device, dtype=torch.float32
        ).reshape_as(current)
        assert prior.isfinite().all() and prior.min() >= 0
        torch.testing.assert_close(
            prior.sum((-1, -2)), torch.ones_like(prior[..., 0, 0]), atol=2e-7, rtol=0
        )
        previous = torch.cat([current[:, :1], prior[:, 1:]], dim=1)
    else:
        previous = torch.cat([current[:, :1], current[:, :-1]], dim=1)
    return previous.flatten(0, 1), current.flatten(0, 1)


def rotate(previous, current):
    def encode(v):
        z = torch.stack([v.roll(-i, 1) for i in range(3)], 1).flatten(2)
        return torch.nn.functional.pad(z, (0, 2)) * 0.5

    x = torch.cat([encode(previous), encode(current)], -1).reshape(-1, 16)
    vectors = train.cross.joint_hypothesis_vectors(
        x, torch.zeros(len(x), device=x.device)
    )
    return vectors, vectors[:, 24:32] - vectors[:, 16:24]


def mixture(current, logits):
    # At equal scores this is the normalized input law, retaining derivatives.
    current = current.double()
    weights = logits.double().softmax(-1) * 3
    mass = current * weights[..., None]
    return mass[..., 1].sum(-1) / mass.sum((-1, -2))


def predict(fn, prev, now, w):
    memory, delta = rotate(prev, now)
    score = fn(memory, delta, w).reshape(-1, 3)
    return mixture(now, score), score


def fit(data, fn, device, constant=False):
    assert [r["version"] for r in data["sets"][:4]] == [803, 806, 820, 825]
    previous, current = inputs(data["sets"][:4], device)
    labels = torch.tensor(
        [s["y"] for s in data["sets"][:4]], device=device, dtype=torch.float32
    ).reshape(-1)
    steps = torch.tensor(data["steps"], device=device, dtype=torch.long)
    assert steps.shape == (64, BATCH) and len(labels) == 8192
    w = torch.zeros(3 if constant else (8, 8), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    history = []
    for index in steps:
        optimizer.zero_grad(set_to_none=True)
        if constant:
            p = mixture(current[index], w)
        else:
            p, _ = predict(fn, previous[index], current[index], w)
        loss = (p - labels[index]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        history.append(float(loss.detach()))
    return w.detach(), history
