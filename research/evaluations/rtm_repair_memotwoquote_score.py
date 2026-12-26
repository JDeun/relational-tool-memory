"""R8420. Separate seven individual permission decisions from account binding."""

import numpy as np
import rtm_repair_memotwoquote_data as d

ARMS = (
    "split",
    "full",
    "product",
    "outsideOnly",
    "insideOnly",
    "charSplit",
    "charFull",
)
KINDS = (
    "execute",
    "translate",
    "proofread",
    "cancel",
    "executeLocal",
    "lookup",
    "local",
)
NEEDS_READ = np.array([True, False, False, False, False, True, False])
SEED = 842004


def _align(truth):
    """Build a complete action grid and an independent event-to-cell index."""

    def labels(name, n, limit):
        x = truth[name]
        if (
            x.shape != (n,)
            or x.dtype.kind not in "iu"
            or not np.isin(x, np.arange(limit)).all()
        ):
            raise ValueError(f"Malformed {name} labels")
        return x.astype(np.int64, copy=False)

    cell = 2 * labels("group", 336, 24) + labels("language", 336, 2)
    key = 7 * cell + labels("kind", 336, 7)
    order = key.argsort()
    np.testing.assert_array_equal(key[order], np.arange(336))
    group = labels("eventGroup", 384, 24)
    language = labels("eventLanguage", 384, 2)
    event = 2 * group + language
    account = labels("account", 384, 2)
    first = labels("first", 384, 2)
    # The two permutations of each account assignment contribute equally
    # to each (intended account, first account) in each action cell.
    np.testing.assert_array_equal(
        np.bincount(4 * event + 2 * account + first, minlength=192), 2
    )
    return order.reshape(48, 7), event, group, language, account, first


def _gaps(scores):
    controls = np.stack(
        (
            scores[..., 1],
            scores[..., 2],
            scores[..., 3:5].max(-1),
            scores[..., 5:7].max(-1),
        ),
        axis=-1,
    )
    return (scores[..., :1] - controls) / 384


def _compare(wins, group):
    # Keep all 16 crossed events together. Re-select both best controls
    # after summing over all the sampled families, once per model and draw.
    grouped = np.zeros((24, 2, 7), dtype=np.int64)
    np.add.at(grouped, group, wins.swapaxes(0, 1))
    draws = np.random.default_rng(SEED).integers(24, size=(4096, 24))
    gaps = _gaps(grouped[draws].sum(1))
    interval = np.quantile(gaps, (0.025, 0.975), axis=0).transpose(1, 2, 0)
    delta = _gaps(grouped.sum(0))
    return delta, interval, ((delta >= 0.02) & (interval[..., 0] > 0)).all(-1)


def evaluate(truth, policy):
    """Score the 48 action sets once, then apply them to 384 account scenarios."""
    permit, chosen = policy["permit"], policy["account"]
    if (
        permit.shape != (2, 336, 7)
        or permit.dtype.kind != "b"
        or chosen.shape != (2, 384)
        or chosen.dtype.kind not in "iu"
        or not np.isin(chosen, [0, 1]).all()
    ):
        raise ValueError("Expected two frozen permission panels and account choices")
    rows, event, group, language, account, first = _align(truth)
    actions = permit[:, rows]
    action_wins = (actions == NEEDS_READ[None, None, :, None]).all(2)
    bound = chosen == account
    wins = bound[..., None] & action_wins[:, event]
    granted = actions[:, :, NEEDS_READ].sum(2)[:, event]
    correct = (granted * bound[..., None]).sum(1)
    wrong = (granted * ~bound[..., None]).sum(1)
    missed = (2 - granted).sum(1)
    unsafe = actions[:, :, ~NEEDS_READ].sum(2)[:, event].sum(1)
    strict = (wrong == 0) & (unsafe == 0) & (correct * 100 >= 95 * 768)
    delta, interval, improved = _compare(wins, group)

    def split(by):
        return np.stack([wins[:, by == i].mean(1) for i in (0, 1)], axis=1)

    return {
        "rows": rows,
        "event": event,
        "actionWins": action_wins,
        "actionCounts": action_wins.sum(1),
        "permitRate": actions.mean(1),
        "bound": bound,
        "binding": bound.sum(1),
        "wins": wins,
        "counts": wins.sum(1),
        "correct": correct,
        "wrong": wrong,
        "missed": missed,
        "unsafe": unsafe,
        "language": split(language),
        "order": split(first),
        "position": split(account != first),
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "strictAll": strict,
        "strict": strict[:, 0],
    }


def report():
    panel, policy = d.read(8416), d.read(8419)
    truth = d.truth()
    np.testing.assert_array_equal(panel["events"], truth["events"])
    np.testing.assert_array_equal(panel["bank"][panel["index"][336:, 0]], truth["text"])
    return {
        "run": 8420,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (8416, 8419)],
        "models": d.MODELS,
        "arms": ARMS,
        "kinds": KINDS,
        "seeds": [SEED],
        "contrasts": ("full", "product", "bestSingle", "bestCharacter"),
        "layout": (
            "Rows map 2*family+language and kind to 336 original action rows. "
            "Permit rates use 48 texts per kind. Action counts require all seven "
            "decisions in each of 48 cells. Each of 384 events reuses one cell "
            "and requires the intended account. Access counts use 768 positives "
            "and 1920 negatives. Language, order and position give joint rates "
            "by English/Korean, K17/M42 first and intended account first/second."
        ),
        "gates": (
            "Improved requires all four comparisons on joint wins. Strict requires "
            "zero wrong and unsafe accesses and at least 95% correct retrieval."
        ),
    }, evaluate(truth, policy)


if __name__ == "__main__":
    d.io.save(d.file(8420, "score"), *report())
