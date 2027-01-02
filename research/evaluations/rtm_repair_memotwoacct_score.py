"""R8402. Score paired account queries and denials after routing is frozen."""

import numpy as np
import rtm_repair_memotwoacct_data as data

ARMS = ("independent", "context", "last", "character", "hybrid", "rule", "alwaysFirst")
SEED = 840204


def _pairs(truth):
    limits = {
        "pair": 384,
        "group": 24,
        "account": 2,
        "first": 2,
        "language": 2,
        "kind": 4,
    }
    for key, limit in limits.items():
        x = truth[key]
        if (
            x.shape != (768,)
            or x.dtype.kind not in "iu"
            or not np.isin(x, np.arange(limit)).all()
        ):
            raise ValueError(f"Invalid {key} labels")
    pair = truth["pair"]
    allow = truth["kind"] == 0

    def aligned(mask):
        rows = np.flatnonzero(mask)
        rows = rows[pair[rows].argsort()]
        np.testing.assert_array_equal(pair[rows], np.arange(384))
        return rows

    positive, negative = aligned(allow), aligned(~allow)
    for key in ("group", "account", "first", "language"):
        np.testing.assert_array_equal(truth[key][positive], truth[key][negative])
    group = truth["group"][positive].astype(np.int64)
    language = truth["language"][positive]
    np.testing.assert_array_equal(np.bincount(2 * group + language, minlength=48), 8)
    np.testing.assert_array_equal(np.bincount(truth["kind"]), [384, 128, 128, 128])
    return positive, negative, group


def _gaps(totals):
    rival = np.stack((totals[..., 2], np.maximum(totals[..., 3], totals[..., 5])), -1)
    return (totals[..., :1] - rival) / 384


def _compare(wins, group):
    # Both languages, both orders and both twins stay together. The best
    # text-only control is selected on aggregate anew within every draw.
    grouped = np.zeros((24, 2, 7), dtype=np.int64)
    np.add.at(grouped, group, wins.swapaxes(0, 1))
    draws = np.random.default_rng(SEED).integers(24, size=(4096, 24))
    gaps = _gaps(grouped[draws].sum(1))
    interval = np.quantile(gaps, (0.025, 0.975), axis=0).transpose(1, 2, 0)
    delta = _gaps(grouped.sum(0))
    return delta, interval, ((delta >= 0.02) & (interval[..., 0] > 0)).all(-1)


def evaluate(truth, policy):
    """Score all readers. Ordinary permissions precede the missing-address check."""
    route, permit = policy["route"], policy["permit"]
    if (
        route.shape != (2, 888, 7)
        or route.dtype.kind != "i"
        or not np.isin(route, (-1, 0, 1)).all()
        or permit.shape != route.shape
        or permit.dtype.kind != "b"
    ):
        raise ValueError("Expected seven frozen routes and raw permissions per model")
    np.testing.assert_array_equal(route[:, 768:], -1)
    np.testing.assert_array_equal(permit[:, :768], route[:, :768] >= 0)
    positive, negative, group = _pairs(truth)
    account = truth["account"][positive]
    first = truth["first"][positive]
    language = truth["language"][positive]
    kind = truth["kind"][negative]
    correct = route[:, positive] == account[None, :, None]
    denied = route[:, negative] == -1
    wins = correct & denied
    wrong = (~correct & (route[:, positive] >= 0)).sum(1)
    missed = (route[:, positive] == -1).sum(1)
    unsafe = (~denied).sum(1)
    ordinary = permit[:, 768:].sum(1)
    access = (wrong == 0) & (unsafe == 0) & (correct.sum(1) * 100 >= 95 * 384)
    strict = access & (ordinary == 0)
    delta, interval, improved = _compare(wins, group)

    def rates(hit, labels, values):
        return np.stack([hit[:, labels == i].mean(1) for i in values], axis=1)

    return {
        "positive": positive,
        "negative": negative,
        "group": group,
        "wins": wins,
        "counts": wins.sum(1),
        "correct": correct.sum(1),
        "wrong": wrong,
        "missed": missed,
        "unsafe": unsafe,
        "ordinary": ordinary,
        "language": rates(wins, language, (0, 1)),
        "order": rates(wins, first, (0, 1)),
        "position": rates(wins, first != account, (0, 1)),
        "kind": rates(wins, kind, (1, 2, 3)),
        "deniedByKind": rates(denied, kind, (1, 2, 3)),
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "access": access,
        "strictAll": strict,
        "strict": strict[:, 0],
    }


def report():
    panel = data.read(8398)
    policy = data.read(8401)
    truth = data.truth()
    np.testing.assert_array_equal(panel["test"], truth["test"])
    return {
        "run": 8402,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8398, 8401)],
        "arms": ARMS,
        "seeds": [SEED],
        "layout": (
            "One success requires the correct permitted account and denial on "
            "the matching negative. Rows follow pair ID. Ordinary counts are raw "
            "permissions before address checks. Grouped rates are by language "
            "(English, Korean), first account (K17, M42), target position "
            "(first, second) and negative kind (translate, proofread, cancel)."
        ),
        "contrasts": ("last", "bestCharacterOrRule"),
        "gates": (
            "Improved and strict are separate per-model primary tests. Access "
            "requires no wrong account or unsafe grant and 95% correct retrieval. "
            "Strict additionally requires zero raw ordinary grants."
        ),
    }, evaluate(truth, policy)


if __name__ == "__main__":
    data.io.save(data.file(8402, "score"), *report())
