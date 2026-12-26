"""R8940. Replay diagnostic budgets, shared corruption ranks and world effects."""

import numpy as np
import rtm_repair_memodayimpact_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile
from rtm_repair_memodaytransfer_check import _orders

eq = np.testing.assert_array_equal
WORLD_SEED = 893401
RANK_SEED = 893402
SAMPLE_SEED = 893403


def _world(seed):
    """Recover the SQL generator's assignment, history and diagnostic offers."""
    rng = np.random.default_rng(int(seed))
    old, changed = np.stack([rng.permutation(8) // 4 for _ in range(16)]).reshape(2, 64)
    source = old.copy()
    source[changed == 1] ^= rng.integers(2, size=32)
    past = _orders(rng, 2)
    record = old[:, None] ^ (rng.random((64, 2)) < 0.2)
    assigned = np.take_along_axis(past, record[..., None], axis=-1)
    _orders(rng, 4)  # Future offers precede the diagnostic draw.
    diagnostic = _orders(rng, 1)[:, 0]
    return np.concatenate((past, assigned), axis=-1), changed, source, diagnostic


def _calls(plain, uncertain, tie):
    """Rank by counting competitors ahead of each policy in its block of eight."""
    _check(plain, (2, 64, 4, 2), "plain")
    n = len(uncertain)
    scores = np.tanh(plain.astype(np.float64, copy=False))
    importance = np.abs(scores[..., 0] - scores[..., 1])
    first = importance[:, :, 0]
    zero = np.zeros_like(first)
    impact = np.stack((zero, first, zero, importance.sum(2)), axis=1).reshape(
        2, 1, 4, 8, 8
    )
    priority = (
        uncertain.reshape(1, n, 1, 8, 8)
        & np.array([True, True, False, True])[None, None, :, None, None]
    )
    rank = tie.reshape(1, n, 1, 8, 8)
    ahead = rank[..., None, :] < rank[..., :, None]
    for key in (impact, priority):
        challenger, current = key[..., None, :], key[..., :, None]
        ahead = (challenger > current) | ((challenger == current) & ahead)
    return (ahead.sum(-1) < 3).reshape(2, n, 4, 64)


def evidence(plain, ep, truth):
    seeds = np.random.default_rng(WORLD_SEED).integers(1, 2**31, size=128)
    eq(ep["seeds"], seeds, err_msg="seeds")
    rng = np.random.default_rng(RANK_SEED)
    tie, error_rank = (
        np.stack([rng.permutation(64) for _ in range(256)])
        .reshape(128, 2, 64)
        .transpose(1, 0, 2)
    )
    eq(ep["tie"], tie, err_msg="tie")
    eq(ep["errorRank"], error_rank, err_msg="errorRank")
    history, changed, source, offers = map(
        np.stack, zip(*map(_world, seeds), strict=True)
    )
    eq(ep["histories"], history, err_msg="histories")
    eq(ep["changed"], changed, err_msg="changed")
    records = history[..., 1] == history[..., 2]
    uncertain = (records[:, :, 0] != records[:, :, 1]) | (changed == 1)
    calls = _calls(plain, uncertain, tie)
    eq(calls.reshape(2, 128, 4, 8, 8).sum(-1), 3)
    eq(ep["calls"], calls, err_msg="calls")

    # The error permutation is common, but only called policies consume ranks.
    rank = error_rank[None, :, None]
    precedes = rank[..., None, :] < rank[..., :, None]
    errors = calls & ((precedes & calls[..., None, :]).sum(-1) < 6)
    eq(errors.sum(-1), 6)
    model, world, arm, policy = np.nonzero(calls)
    reply = source[world, policy] ^ errors[model, world, arm, policy]
    observed = np.full((*calls.shape, 3), -1, dtype=np.int64)
    observed[calls, :2] = offers[world, policy]
    observed[calls, 2] = offers[world, policy, reply]
    eq(ep["observed"], observed, err_msg="observed")
    choice = np.broadcast_to(records[None, :, None, :, 0], calls.shape).astype(np.int64)
    choice[calls] = reply
    group = np.where(calls, 0, np.where(uncertain[None, :, None], 1, 2))
    eq(ep["choice"], choice, err_msg="choice")
    eq(ep["group"], group, err_msg="group")

    reports = truth["truth"]
    _check(reports, (64, 4, 2), "reports", codes=2)
    eq(np.sort(reports @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    eq(truth["source"], source, err_msg="source")
    eq(truth["target"], reports[np.arange(64), :, source], err_msg="target")


def _paired(counts):
    """Bootstrap worlds without treating repeated reports as fresh observations."""
    primary = counts[:, :, 1, 0]
    net = np.concatenate(
        (
            primary - counts[:, :, 0, 0],
            primary[:, :, 2:3] - counts[:, :, 1, 1:, 2],
        ),
        axis=-1,
    )
    draws = np.random.default_rng(SAMPLE_SEED).integers(128, size=(4096, 128))
    ci = np.empty((2, 5, 2))
    for model, k in np.ndindex(2, 5):
        samples = np.sort(net[model, draws, k].sum(1)) / 128
        ci[model, k] = [_percentile(samples, q) for q in (0.025, 0.975)]
    effect = net.sum(1) / 128
    lower = ci[..., 0]
    return {
        "effect": effect,
        "ci": ci,
        "passed": ((effect[:, [0, 2]] >= 1) & (lower[:, [0, 2]] > 0)).all(1),
        "edit": ((effect[:, 3:] >= 4) & (lower[:, 3:] > 0)).all(1),
    }


def replay(ep, pred, truth):
    if (
        pred.shape != (2, 3, 3, 2, 64, 4)
        or pred.dtype.kind not in "biu"
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError("Expected a binary prediction for every intervention")
    counts = np.zeros((2, 128, 4, 3, 3), dtype=np.int64)
    for model in range(2):
        # Lookup is fixed once per policy. No individual request can change it.
        lookup = pred[model].transpose(1, 2, 3, 0, 4)
        chosen = lookup[ep["group"][model], ep["choice"][model], np.arange(64)]
        correct = chosen == truth["target"][:, None, :, None, :]
        counts[model, ..., 0] = correct[..., 0].sum(2)
        counts[model, ..., 1] = correct[..., 1:].sum((2, 4))
    counts[..., 2] = counts[..., 0] + counts[..., 1]
    return {
        "counts": counts,
        "mean": counts.sum(1) / 128,
        "sourceHits": (ep["choice"] == truth["source"][None, :, None]).sum(-1),
        **_paired(counts),
    }


def verify(plain, ep, lock, truth, score):
    evidence(plain, ep, truth)
    checked = replay(ep, lock["pred"], truth)
    if checked.keys() != score.keys():
        raise ValueError("Unverified or missing score field")
    for key, value in checked.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    obs, ep, lock, score = map(data.read, (8934, 8935, 8938, 8939))
    checked = verify(obs["plain"], ep, lock, data.labels(ep["seeds"]), score)
    return {
        "run": 8940,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8934, 8935, 8938, 8939)],
        "layout": (
            "Independent replay of worlds, tied allocations, budget and corruption, "
            "selected observations, response counts and paired world effects. "
            "Uses locked potential predictions for each group and source."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checked["passed"],
        "edit": checked["edit"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8940, "verify"), *report())
