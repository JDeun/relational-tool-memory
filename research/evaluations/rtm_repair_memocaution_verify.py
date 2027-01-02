"""R7700. Independent six-state replay of the five confidence policies."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memodrift_verify import _binary


def _validate(z):
    start = _binary(z["start"], (21, 256, 2))
    truth = _binary(z["truth"], (21, 256, 64, 2))
    seen = _binary(z["seen"], (21, 256, 64))
    for side in (0, 1):
        np.testing.assert_array_equal(seen[..., side::2], truth[..., side::2, side])
    # Only extremes of the generator impose structural zeros. Neither
    # the true rate nor the regime schedule is passed to the filter.
    t = np.arange(64)
    joint = np.stack(
        [
            np.ones(64, bool),
            np.zeros(64, bool),
            np.zeros(64, bool),
            t < 32,
            (t < 24) | (t >= 48),
            (t // 8) % 2 == 0,
            np.zeros(64, bool),
        ]
    )
    exclusive = np.zeros_like(joint)
    exclusive[2] = True
    exclusive[4] = (t >= 24) & (t < 48)
    prior = np.concatenate((start[:, :, None, :], truth[:, :, :-1]), axis=2)
    changes = (truth != prior).sum(axis=-1).reshape(3, 7, 256, 64)
    if np.any((changes == 1) & joint[:, None, :]) or np.any(
        (changes == 2) & exclusive[:, None, :]
    ):
        raise ValueError("Impossible change under the simulated schedule")
    return start, seen, truth


def _kernels():
    # State (r,e) means assumed regime r and a change e since the
    # hidden tool's last observation. The next disclosure is this tool.
    # d is its difference from that last observation, so d XOR e is
    # its new flip, while g is the new hidden bit for the opposite tool.
    kernel = np.zeros((2, 6, 6), np.int64)
    for d, r, e, s, g in np.ndindex(2, 3, 2, 3, 2):
        hazard = 1 + 45 * (r == s)
        both = (0, 1, 5)[s]
        flip = d ^ e
        weight = ((15 + both, 5 - both), (5 - both, both))[flip][g]
        kernel[d, 2 * r + e, 2 * s + g] = hazard * weight
    np.testing.assert_array_equal(kernel.sum(axis=(0, 2)), 48 * 25)
    return kernel


def _switch(chance):
    # The last-observation reader (index 2) never switches.
    cuts = np.array([0.75, 0.5, 1.0, 0.625, 0.875])
    return np.asarray(chance)[..., None] > cuts + 1e-12


def predict(start, seen):
    n, paths, steps = seen.shape
    kernel = _kernels()
    last = start.reshape(-1, 2).copy()
    post = np.zeros((n * paths, 6))
    post[:, ::2] = 1 / 3
    result = np.empty((n * paths, steps, 5, 2), np.int8)
    for t, observed in enumerate(seen.reshape(-1, steps).T):
        side = t % 2
        changed = last[:, side] != observed
        joint = np.where(changed[:, None], post @ kernel[1], post @ kernel[0])
        post = joint / joint.sum(axis=1, keepdims=True)
        last[:, side] = observed
        result[:, t] = last[:, None, :]
        result[:, t, :, 1 - side] ^= _switch(post[:, 1::2].sum(axis=1))
    return result.reshape(n, paths, steps, 5, 2)


def recount(x, truth, pick):
    vote = np.asarray(x["vote"])
    if (
        vote.shape != (2, 4, 1024, 20)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Invalid R7689 votes")
    restore = np.all(pick == truth[..., None, :], axis=-1).mean(axis=1)
    # Each chosen world contributes its own signed display margin.
    # Group by that world, summing the sign of the *true* parity.
    direction = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
    margin = np.einsum("d,mwdk->wmk", direction, vote)
    world = 2 * pick[..., 0] + pick[..., 1]
    target = np.where(truth[..., 0] == truth[..., 1], 1, -1)
    weights = np.stack(
        [((world == w) * target[..., None]).sum(axis=(1, 2)) for w in range(4)], axis=-1
    )
    response = 0.5 + np.einsum("spw,wmk->spmk", weights, margin) / (
        2 * 1024 * truth.shape[1] * truth.shape[2]
    )
    return {"restore": restore, "response": response}


def verify(x, z, y):
    start, seen, truth = _validate(z)
    pick = predict(start, seen)
    _check({"pick": _binary(z["pick"], pick.shape)}, {"pick": pick})
    result = recount(x, truth, pick)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memocaution_policy as p
    import rtm_repair_memofactor_data as src

    sources = (7689, 7698, 7699)
    paths = (src.file(7689, "policy"), p.file(7698, "policy"), p.file(7699, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7700,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Use two six-state observation kernels under the assumed marginal rate only. Check every threshold and compute response by true parity within each selected world.",
    }
    if save:
        p.io.save(p.file(7700, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
