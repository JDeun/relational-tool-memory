"""R8517. Reconstruct two complementary sources and branch-local route choices."""

import numpy as np
from rtm_repair_memodayflow_check import _filter
from rtm_repair_memodaymix_post import _same
from rtm_repair_memodaythird_check import check as check_plan
from rtm_repair_memodaythird_check import joint


def _receipts(public, extra, route, fork, seed, streams, length):
    """Reconstruct the diagnostic result on the selected account in each quartet."""
    n = streams * length
    if (
        fork.shape != (n,)
        or fork.dtype.kind not in "iu"
        or (fork < 0).any()
        or (fork > 3).any()
    ):
        raise ValueError("Invalid grading fork")
    mask = public["selected"][0]
    if not (mask.reshape(streams // 4, 4, length).sum(axis=1) == 1).all():
        raise AssertionError("Expected one extra query per quartet and time")

    rng = np.random.default_rng(seed)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    exceptional = rng.integers(4, size=(n, 8)) == 0
    shifts = rng.integers(1, 4, size=(n, 8))
    h = (a[np.arange(n), old] + exceptional * shifts) % 4
    np.testing.assert_array_equal(public["a"], a)
    np.testing.assert_array_equal(public["h"], h)
    change = rng.integers(1, 4, size=n)
    rows = np.flatnonzero(mask)
    sku = public["sku"][rows]
    provider = (old[rows] + (fork[rows] // 2) * change[rows]) % 4
    keep = (fork[rows] % 2 == 1) & exceptional[rows, sku]
    fresh = np.where(keep, h[rows, sku], a[rows, provider, sku])
    source = np.random.default_rng(seed + 2)
    groups = streams // 4
    initial = source.integers(2, size=groups)
    flips = source.random((groups, length - 1)) < 0.04
    state = np.column_stack((initial, flips)).cumsum(axis=1) % 2
    active = state.repeat(4, axis=0).ravel()[rows]
    risk = np.where(route[rows] == active, 0.02, 0.98)
    draws = source.random((2, n))
    stale = np.zeros(n, dtype=bool)
    stale[rows] = draws[route[rows], rows] < risk
    archived = h[rows, sku]
    expected = np.where(stale[rows], archived, fresh)
    np.testing.assert_array_equal(extra[0, rows], expected)
    changed = np.zeros(n, dtype=bool)
    changed[rows] = stale[rows] & (archived != fresh)
    return stale, changed


def _source(m, echo, route, hazard, rates, branch):
    """Check causal routing on the original ledger and reuse it on replays."""
    # Each route indexes the likelihood vector for the two possible states.
    channels = np.array([rates, rates[::-1]], dtype=np.float64)
    transition = np.array([[1 - hazard, hazard], [hazard, 1 - hazard]])
    p = np.full((len(m), 2), 0.5)
    result = np.empty_like(m, dtype=np.float64)
    run = np.zeros(len(m), dtype=np.int64)
    streak = np.zeros_like(run)
    for t in range(m.shape[1]):
        chosen = route[:, t]
        if branch == 0:
            np.testing.assert_array_equal(chosen, np.round(p[:, 1], 12) > 0.5)
        elif branch == 1:
            np.testing.assert_array_equal(chosen, t % 2)
        elif branch == 2:
            np.testing.assert_array_equal(chosen, streak)
            run = np.where(echo[:, t], run + 1, 0)
            streak ^= run == 3
            run[run == 3] = 0
        # Integrate out the hidden source state before observing the reply.
        rate = channels[chosen]
        result[:, t] = (p * rate).sum(axis=1)
        match = rate + (1 - rate) * m[:, t, None]
        p *= np.where(echo[:, t, None], match, (1 - rate) * (1 - m[:, t, None]))
        total = p.sum(axis=1, keepdims=True)
        if (total <= 0).any():
            raise AssertionError("Impossible echo event")
        p = (p / total) @ transition
    return result


def _forecast(
    public, replies, route, length, law, hazard, rates, mass=None, branch=None
):
    n = len(replies)
    filtered = _filter(public, n // length, length, *law)
    if mass is None:
        mass = joint(public, filtered["prior"], *law[1:])
    two = filtered["filter"]
    mask = public["selected"][0].reshape(-1, 4, length)
    np.testing.assert_array_equal(mask.sum(axis=1), 1)
    # Track the source once per quartet, even when allocation swaps streams.
    rows = (np.arange(n).reshape(mask.shape) * mask).sum(axis=1)
    sku = public["sku"][rows]
    archived = public["h"][rows, sku]
    echo = archived == replies[rows]
    g, t = np.indices(rows.shape)
    fresh = mass[rows, sku]
    m = fresh[g, t, archived].sum(axis=-1)
    adaptive = _source(m, echo, route[rows], hazard, rates, branch)
    forecast = np.broadcast_to(two, (3, n, 4)).copy()
    trust = np.zeros((2, n))
    for i, q in enumerate((adaptive, np.full_like(adaptive, 0.5))):
        # Joint mass of transmitted response and target under a mixture of
        # the fresh joint and a point response carrying the original marginal.
        mix = (1 - q[..., None, None]) * fresh
        mix[g, t, archived] += q[..., None] * two[rows]
        np.testing.assert_allclose(mix.sum(axis=-2), two[rows], rtol=0, atol=1e-12)
        np.testing.assert_allclose(mix.sum(axis=(-2, -1)), 1.0, rtol=0, atol=1e-12)
        seen = mix[g, t, replies[rows]]
        total = seen.sum(axis=-1, keepdims=True)
        if not (total > 0).all():
            raise AssertionError("Impossible diagnostic reply")
        forecast[i + 1, rows] = seen / total
        evidence = (1 - q) * m
        trust[i, rows] = np.where(echo, evidence / (q + evidence), 1.0)
    return forecast, trust


def verify(public, extra_dict, policy, truth, test, branch):
    """Verify both response laws, wrong-history controls and hidden source masks."""
    if (
        isinstance(branch, (bool, np.bool_))
        or not isinstance(branch, (int, np.integer))
        or branch not in (0, 1, 2)
    ):
        raise ValueError("Expected an adaptive, rotating or streak branch")
    seed, streams, length, *params_test = test
    n = streams * length
    choice = np.asarray(policy["choice"])
    if (
        streams < 4
        or streams % 4
        or length < 1
        or len(public["h"]) != n
        or choice.shape != (2, 3, n, 36)
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 3).any()
    ):
        raise ValueError("Expected grouped streams and 36 valid choices")
    for key in ("previous", "wrongPrevious"):
        prior_day = np.asarray(public[key])
        if (
            prior_day.shape != (n,)
            or prior_day.dtype.kind != "i"
            or (prior_day < -1).any()
            or (prior_day > 3).any()
            or not np.array_equal(prior_day == -1, np.arange(n) % length == 0)
        ):
            raise ValueError(f"Invalid {key} feedback")
    mass = check_plan(public, public, length)
    extra = np.asarray(extra_dict["extra"])
    if (
        extra.shape != (1, n)
        or extra.dtype != np.int64
        or (extra < -1).any()
        or (extra > 3).any()
    ):
        raise ValueError("Invalid third receipt codes")
    np.testing.assert_array_equal(extra[0] >= 0, public["selected"][0])
    route = np.asarray(extra_dict["route"])
    if (
        route.shape != (n,)
        or route.dtype != np.int64
        or (route < -1).any()
        or (route > 1).any()
    ):
        raise ValueError("Invalid route codes")
    np.testing.assert_array_equal(route >= 0, public["selected"][0])
    idx = np.arange(n)
    archived = public["h"][idx, public["item"]]
    np.testing.assert_array_equal(choice[..., 25], np.broadcast_to(archived, (2, 3, n)))
    training = ((1 / 32, 0.1, 0.9), 1 / 32, (0.1, 0.9))
    train, trust = _forecast(
        public, extra[0], route, length, *training, mass=mass, branch=branch
    )
    wrong = {**public, "previous": public["wrongPrevious"]}
    _, altered = _forecast(wrong, extra[0], route, length, *training)
    for key, ref in zip(
        ("trust", "fixed", "wrongTrust", "wrongFixed"), (*trust, *altered), strict=True
    ):
        _same(extra_dict[key], ref, key)
    test_values, _ = _forecast(
        public, extra[0], route, length, params_test, 0.04, (0.02, 0.98)
    )
    for start, key, expected in (
        (26, "trainExtra", train),
        (29, "testExtra", test_values),
    ):
        _same(policy[key], expected, key)
        predicted = policy[key].argmax(axis=-1).T
        actual = choice[..., start : start + 3]
        np.testing.assert_array_equal(actual, np.broadcast_to(predicted, actual.shape))
    # A tie between the original two candidates goes to the later proposal.
    posterior = policy["trainExtra"][1]
    a, b = choice[..., 2], choice[..., 1]
    veto = np.where(posterior[idx, a] > posterior[idx, b], a, b)
    np.testing.assert_array_equal(choice[..., 32], veto)
    return _receipts(
        public, extra, route, np.asarray(truth["fork"]), seed, streams, length
    )
