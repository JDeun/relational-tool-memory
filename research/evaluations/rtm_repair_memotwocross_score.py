"""R8432. Cross frozen account routes and delivery readers on four new histories."""

import numpy as np
import rtm_repair_memomatrix_data as sql
import rtm_repair_memotwoacct_data as old
from rtm_repair_memotwoacct_score import _pairs

ROUTES = ("independent", "context", "mirroredContext")
ARMS = ("internal", "external", "direct", "off", "shortInternal", "bayes", "archived")
DIRECT = (1, 2, 5, 6)
HISTORY = (842801, 842802, 842803, 842804)
FORK = (842811, 842812, 842813, 842814)
SEED = 843204


def _gaps(counts):
    best = counts[..., DIRECT].max(-1)
    controls = np.stack(
        (
            counts[..., 2, 3],
            counts[..., 2, 5],
            best[..., 2],
            best.max(-1),
            counts[..., 1, 0],
            counts[..., 0, 0],
        ),
        axis=-1,
    )
    return (counts[..., 2, 0, None] - controls) / 1536


def _compare(wins, group):
    # Aggregate both languages and all four histories before drawing a family.
    # The route and reader of the strongest direct control can vary by draw.
    grouped = np.zeros((24, 2, 3, 7), dtype=np.int64)
    np.add.at(grouped, group, wins.sum(1).swapaxes(0, 1))
    draws = np.random.default_rng(SEED).integers(24, size=(4096, 24))
    gaps = _gaps(grouped[draws].sum(1))
    interval = np.quantile(gaps, (0.025, 0.975), axis=0).transpose(1, 2, 0)
    delta = _gaps(grouped.sum(0))
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return delta, interval, passed[:, :4].all(1), passed[:, 4:].all(1)


def _validate(access, choice, days, context):
    for x, shape, lo, hi in (
        (access, (2, 4, 888, 3), -1, 191),
        (choice, (2, 4, 888, 3, 7), -1, 3),
        (days, (4, 192, 8), 0, 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in ("i" if lo < 0 else "iu")
            or x.min() < lo
            or x.max() > hi
        ):
            raise ValueError("Invalid account or delivery-day codes")
    if np.any((access[..., None] == -1) != (choice == -1)):
        raise ValueError("Declined requests and missing predictions must coincide")
    if np.any(access[:, :, 768:] != -1):
        raise ValueError("An ordinary prompt attempted an account read")
    opened = access[:, :, :768]
    if np.any((opened >= 0) & (opened // 2 != context[None, None, :, None])):
        raise ValueError("A route accessed an unrelated account pair")


def evaluate(truth, policy, days):
    """Score all 1536 paired requests, including declines and incorrect routes."""
    positive, negative, group = _pairs(truth)
    context, sku = truth["context"], truth["sku"]
    for x, valid in ((context, range(96)), (sku, range(4, 8))):
        if x.shape != (768,) or x.dtype.kind not in "iu" or not np.isin(x, valid).all():
            raise ValueError("Invalid task context or SKU")
        np.testing.assert_array_equal(x[positive], x[negative])
    access, choice = policy["access"], policy["choice"]
    _validate(access, choice, days, context)
    key = 2 * context.astype(np.int64) + truth["account"]
    target = days[:, key, sku]
    opened = access[:, :, positive] >= 0
    routed = access[:, :, positive] == key[None, None, positive, None]
    unsafe = access[:, :, negative] >= 0
    right_day = choice[:, :, positive] == target[None, :, positive, None, None]
    wins = (routed & ~unsafe)[..., None] & right_day
    # Compare the two day readers on correctly opened positives even when
    # the negative twin failed. This is distinct from the joint success rate.
    internal_day, bayes_day = right_day[..., 0], right_day[..., 5]
    outcomes = np.stack(
        (
            internal_day & bayes_day,
            internal_day & ~bayes_day,
            ~internal_day & bayes_day,
            ~internal_day & ~bayes_day,
        ),
        axis=-1,
    )
    unique = (routed[..., None] & outcomes).sum((1, 2))
    by_world = wins.sum(2)
    delta, interval, internal, routing = _compare(wins, group)
    return {
        "key": key,
        "target": target,
        "positive": positive,
        "negative": negative,
        "group": group,
        "wins": wins,
        "counts": by_world.sum(1),
        "byWorld": by_world,
        "correct": routed.sum((1, 2)),
        "wrong": (opened & ~routed).sum((1, 2)),
        "unsafe": unsafe.sum((1, 2)),
        "missed": (~opened).sum((1, 2)),
        "unique": unique,
        "delta": delta,
        "interval": interval,
        "internal": internal,
        "routing": routing,
    }


def report():
    import rtm_repair_memotwocross_data as data

    panel, policy = old.read(8398), data.read(8431)
    truth = old.truth()
    np.testing.assert_array_equal(panel["test"], truth["test"])
    access = policy["access"]
    if np.any(access != access[:, :1]):
        raise ValueError("A frozen route changed with the delivery history")
    if np.any((access >= 0) != (access[..., :1] >= 0)):
        raise ValueError("The three routes must share one permission decision")
    # Only the grader reconstructs the selected private world of each store.
    days = []
    for seed, draw in zip(HISTORY, FORK, strict=True):
        fork = np.random.default_rng(draw).integers(4, size=192)
        days.append(sql.simulate(seed, 192, True)["y"][np.arange(192), fork])
    return {
        "run": 8432,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8398, 8431)],
        "models": data.MODELS,
        "routes": ROUTES,
        "arms": ARMS,
        "direct": DIRECT,
        "seeds": [*HISTORY, *FORK, SEED],
        "contrasts": (
            "off",
            "bayes",
            "sameRouteBest",
            "allRoutesBest",
            "context",
            "independent",
        ),
        "layout": (
            "Wins by model, history, pair ID, account route and reader. Counts use "
            "1536 pairs. Each win needs the right account and day plus no negative "
            "read. Access counts combine four histories. On correctly addressed "
            "positives, unique counts both days correct, internal only, Bayes only "
            "and neither, regardless of negative access."
        ),
    }, evaluate(truth, policy, np.stack(days))


if __name__ == "__main__":
    import rtm_repair_memotwocross_data as data

    data.io.save(data.file(8432, "score"), *report())
