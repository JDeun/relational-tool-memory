"""R7694. Alternating observations reduce each regime to one latent change bit."""

import numpy as np
from rtm_repair_apimemo_verify import _check


def schedule():
    t = np.arange(64)
    return np.stack(
        [
            np.full(64, 2),
            np.ones(64, int),
            np.zeros(64, int),
            np.where(t < 32, 2, 1),
            np.where((24 <= t) & (t < 48), 0, 2),
        ]
    )


def _binary(a, shape):
    x = np.asarray(a)
    if x.shape != shape or x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid binary state history")
    return x.astype(np.int8, copy=False)


def _check_history(z):
    start = _binary(z["start"], (5, 512, 2))
    truth = _binary(z["truth"], (5, 512, 64, 2))
    seen = _binary(z["seen"], (5, 512, 64))
    regimes = schedule()
    np.testing.assert_array_equal(z["regime"], regimes)
    for side in (0, 1):
        np.testing.assert_array_equal(seen[..., side::2], truth[..., side::2, side])
    previous = np.concatenate((start[:, :, None], truth[:, :, :-1]), axis=2)
    changes = (truth != previous).sum(-1)
    if np.any((changes == 1) & (regimes[:, None] == 2)) or np.any(
        (changes == 2) & (regimes[:, None] == 0)
    ):
        raise ValueError("Impossible transition under the assigned regime")
    return start, seen, regimes, truth


def predict(start, seen, regimes):
    """Use just public data. Only the regime-aware control receives the schedule."""
    scenarios, paths, steps = seen.shape
    last = start.copy()
    choices = np.empty((scenarios, paths, steps, 5, 2), np.int8)
    # Each posterior is indexed by (regime, hidden XOR last observed).
    # The exact current value on the other side is already known.
    post = np.zeros((4, scenarios, paths, 3, 2))
    post[:2, ..., 0] = 1 / 3
    post[2, ..., 0, 0] = 1
    post[3, ..., 2, 0] = 1
    # Integer transition weights in units of 1/25.
    both = np.array([0, 1, 5])
    single = 5 - both
    for t in range(steps):
        side = t % 2
        other = 1 - side
        delta = (seen[:, :, t] != last[:, :, side])[None, :, :, None]
        post[0] = (15 * post[0] + post[0].mean(axis=-2, keepdims=True)) / 16
        informed = np.eye(3)[regimes[:, t]][:, None, :, None]
        post[2] = informed * post[2].sum(axis=-2, keepdims=True)

        # At t-1 the hidden side was exactly the side disclosed now.
        # No change to that side means its old latent bit equalled delta.
        steady = np.where(delta, post[..., 1], post[..., 0])
        moved = np.where(delta, post[..., 0], post[..., 1])
        post[..., 0] = steady * (15 + both) + moved * single
        post[..., 1] = steady * single + moved * both
        evidence = post.sum(axis=(-1, -2))
        # Even the simultaneous-only law can explain either single
        # observation with probability at least 1/5. No reset is needed.
        if np.any(evidence < 5 - 1e-12) or np.any(evidence > 20 + 1e-12):
            raise ArithmeticError("Unexpected one-side evidence probability")
        post /= evidence[..., None, None]
        change = post[..., 1].sum(axis=-1) > 0.5 + 1e-12
        last[:, :, side] = seen[:, :, t]
        current = choices[:, :, t]
        current[:] = last[:, :, None, :]
        for j, method in enumerate((0, 1, 3, 4)):
            current[:, :, method, other] ^= change[j]
    np.testing.assert_array_equal(
        choices[..., 4, 0] ^ choices[..., 4, 1],
        np.broadcast_to(start[:, :, 0, None] ^ start[:, :, 1, None], seen.shape),
    )
    return choices


def recount(x, truth, pick):
    vote = np.asarray(x["vote"])
    if (
        vote.shape != (2, 4, 1024, 20)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Invalid R7689 vote table")
    actual = 2 * truth[..., 0] + truth[..., 1]
    chosen = 2 * pick[..., 0] + pick[..., 1]
    restore = (actual[..., None] == chosen).mean(axis=1)
    # A/B reversals and both option swaps precede comparison with the
    # *true* world. Count each possible (true, chosen) pair separately.
    display = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
    target = np.outer([1, -1, -1, 1], display)
    credit = np.einsum("td,mpdj->tpmj", target, vote) + 1024
    response = np.empty((5, 5, 2, 20))
    for s, m in np.ndindex(5, 5):
        code = 4 * actual[s] + chosen[s, :, :, m]
        counts = np.bincount(code.ravel(), minlength=16).reshape(4, 4)
        response[s, m] = np.einsum("tp,tpmj->mj", counts, credit) / (2048 * code.size)
    return {"restore": restore, "response": response}


def verify(x, z, y):
    start, seen, regimes, truth = _check_history(z)
    pick = predict(start, seen, regimes)
    _check({"pick": z["pick"]}, {"pick": pick})
    result = recount(x, truth, pick)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memodrift_policy as p
    import rtm_repair_memofactor_data as src

    sources = (7689, 7692, 7693)
    paths = (src.file(7689, "policy"), p.file(7692, "policy"), p.file(7693, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7694,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Reduce each regime to one unobserved change bit. Verify all pre-score choices, then recount true and selected world pairs over all displays.",
    }
    if save:
        p.io.save(p.file(7694, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
