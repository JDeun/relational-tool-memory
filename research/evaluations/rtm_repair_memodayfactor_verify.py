"""R8809. Replay held-out suffixes, frozen heads and the four paired cells."""

import numpy as np
import rtm_repair_memodayfactor_data as data
import rtm_repair_memodayonestate_data as prior
from rtm_repair_memodayonestate_verify import _check, _gate, _pick, _unit

eq = np.testing.assert_array_equal


def coverage(train, future):
    """Use the displayed source order, including aliases across policies."""
    used = np.zeros((2, 8, 2, 8, 8), dtype=bool)
    for split, pairs in enumerate((train, future)):
        _check(pairs, (64, 16 if split == 0 else 4, 2), "offers", codes=8)
        for i, rows in enumerate(pairs):
            for j, (a, b) in enumerate(rows):
                if a == b:
                    raise ValueError("The two sources must propose distinct digits")
                key = (i // 8, (i // 2 + j) % 2, a, b)
                if split and used[(slice(None), *key)].any():
                    raise ValueError("Repeated or previously trained suffix")
                used[(split, *key)] = True
    counts = used.sum(axis=(-1, -2))
    eq(counts[1], 16)
    return counts


def _learned(hidden, means, weights, pairs):
    rows = []
    for arm, head in enumerate((0, 1, 1, 2, 2, 1, 1)[: hidden.shape[1]]):
        features = _unit(hidden[:, arm], means[head])
        rows.append(_pick(features @ weights[head], pairs))
    return np.stack(rows, axis=1)


def train_counts(hidden, train, means, weights):
    _check(hidden, (64, 5, 16, means.shape[-1]), "trainHidden")
    pred = _learned(hidden, means, weights, train)
    return np.array(
        [
            np.count_nonzero(
                (pred[:, a] == train[:, :, 0]) & (pred[:, b] == train[:, :, 1])
            )
            for a, b in ((0, 0), (1, 2), (3, 4))
        ]
    )


def decode(hidden, scores, future, means, weights):
    """Read one cell without looking at any policy's chosen source."""
    _check(hidden, (64, 7, 4, means.shape[-1]), "hidden")
    _check(scores, (64, 7, 4, 8), "scores")
    pred = _learned(hidden, means, weights, future)
    scores = scores.astype(np.float64)
    native = np.stack([_pick(scores[:, arm], future) for arm in range(7)], axis=1)
    contrast = np.empty((64, 2, 2, 4), dtype=np.int64)
    for k, (a, b) in enumerate(((1, 2), (3, 4))):
        for bit in range(2):
            chosen, other = (b, a) if bit else (a, b)
            contrast[:, k, bit] = _pick(scores[:, chosen] - scores[:, other], future)
    return pred, native, contrast


def outcomes(
    cell, pred, native, contrast, future, choice, target, math_scores, arithmetic
):
    """Use the wording-specific arithmetic labels and each policy's chosen bit."""
    p = np.arange(64)
    _check(math_scores, (64, 7, 8), "mathScores")
    _check(arithmetic, (64,), "arithmetic", codes=8)
    template, offset = np.divmod(p, 8)
    expected = offset + 3 * template if cell < 2 else 5 * offset + template
    eq(arithmetic, expected % 8)
    math_hits = np.array(
        [
            np.count_nonzero(math_scores[p, arm].argmax(-1) == arithmetic)
            for arm in (0, 1 + choice, 3 + choice)
        ]
    )
    hits = np.zeros(9, dtype=np.int64)
    instructed = np.zeros((8, 2), dtype=np.int64)
    groups = np.zeros((8, 4), dtype=np.int64)
    for i, bit in enumerate(choice):
        for k in range(8):
            if k < 6:
                rows = pred if k < 3 else native
                arms = ((0, 0), (1, 2), (3, 4))[k % 3]
                pair = rows[i, list(arms)]
            else:
                pair = contrast[i, k - 6]
            follows = pair == future[i].T
            instructed[k] += follows.sum(axis=1)
            groups[k, i // 16] += np.count_nonzero(follows[0] & follows[1])
            hits[k] += np.count_nonzero(pair[bit] == target[i])
        hits[8] += np.count_nonzero(future[i, :, bit] == target[i])
    joint = groups.sum(axis=1)
    damaged = np.count_nonzero(pred[:, 5] == pred[p, 2 - choice])
    restored = np.count_nonzero(pred[:, 6] == pred[p, 1 + choice])
    return {
        "hits": hits,
        "instructed": instructed,
        "joint": joint,
        "byGroup": groups,
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "passed": _gate(instructed, joint, hits, math_hits, damaged, restored),
        "directWin": False,
    }


def effects(joint, groups, training):
    """Positive means a loss. The third contrast is wording minus alphabet."""
    dd, dn, ld, ln = joint
    conditional = np.stack((dd - dn, ld - ln, dd - ld, dn - ln), axis=-1) / 256
    symbol = conditional[..., :2].mean(-1)
    wording = conditional[..., 2:].mean(-1)
    interaction = conditional[..., 2] - conditional[..., 3]
    differences = groups[1] - groups[2]
    eq(differences.sum(-1), dn - ld)
    hypothesis = ((dn[:, 1] - ld[:, 1]) * 100 >= 5 * 256) & (
        (differences[:, 1] > 0).sum(-1) >= 3
    )
    loss = training - 4 * dd[:, :3]
    return {
        "effects": np.stack([symbol, wording, wording - symbol, interaction], axis=-1),
        "conditional": conditional,
        "groupDiff": differences / 64,
        "hypothesis": hypothesis,
        "trainGap": loss / 1024,
        "trainFail": 5 * loss[:, 1] >= 1024,
    }


def _evidence(obs, choice, source):
    _check(choice, (64,), "choice", codes=2)
    _check(source, (64,), "source", codes=2)
    bits = obs["histories"][:, :, 1] == obs["histories"][:, :, 2]
    priority = (bits[:, 0] != bits[:, 1]) | (obs["changed"] == 1)
    rng = np.random.default_rng(880303)
    selected = np.zeros(64, dtype=bool)
    for i in range(0, 64, 8):
        indices = i + rng.permutation(8)
        selected[sorted(indices, key=lambda j: not priority[j])[:3]] = True
    eq(obs["calls"], selected)
    eq(obs["probe"][~selected], -1)
    eq(obs["probe"][selected, 1] == obs["probe"][selected, 2], source[selected])
    eq(np.where(selected, source, bits[:, 0]), choice)
    eq(obs["choice"], choice)


def report():
    obs, ep, lock, score = map(data.read, (8803, 8804, 8807, 8808))
    train = prior.read(8778)["train"]
    frozen = prior.read(8782)
    choice, future = ep["choice"], obs["future"]
    counts = coverage(train, future)
    eq(counts[0].sum(), 592)
    truth = data.labels()
    source, target = truth["source"], truth["target"]
    _evidence(obs, choice, source)
    eq(target, future[np.arange(64), :, source])
    eq(score["target"], np.stack([target] * 4))
    eq(score["correctSources"], np.full(4, np.count_nonzero(choice == source)))
    rows = [[] for _ in range(4)]
    training = []
    for model in range(2):
        means = frozen[f"means{model}"]
        weights = frozen[f"weights{model}"]
        train_hidden = prior.read(8780 + model)["trainHidden"]
        training.append(train_counts(train_hidden, train, means, weights))
        raw = data.read(8805 + model)
        for cell in range(4):
            decoded = decode(
                raw["hidden"][cell], raw["scores"][cell], future, means, weights
            )
            for name, value in zip(
                ("pred", "native", "contrast"), decoded, strict=True
            ):
                eq(lock[name][cell, model], value, strict=True, err_msg=name)
            rows[cell].append(
                outcomes(
                    cell,
                    *decoded,
                    future,
                    choice,
                    target,
                    raw["mathScores"][cell],
                    raw["arithmetic"][cell],
                )
            )
    training = np.stack(training)
    eq(lock["trainJoint"], training)
    checked = {
        k: np.asarray([[r[k] for r in cell] for cell in rows]) for k in rows[0][0]
    }
    checked.update(effects(checked["joint"], checked["byGroup"], training))
    for key, value in checked.items():
        eq(score[key], value, err_msg=key)
    return {
        "run": 8809,
        "registration": data.REG,
        "sources": [prior.PINS[n] for n in (8778, 8780, 8781, 8782)]
        + [data.PINS[n] for n in range(8803, 8809)],
        "layout": "Suffix counts by train/test, template and display order. Frozen reader replay, arithmetic labels, paired outcomes and wording minus symbol losses.",
    }, {
        "coverage": counts,
        "reproduced": np.ones((4, 2), dtype=bool),
        "hypothesis": checked["hypothesis"],
        "trainFail": checked["trainFail"],
        "passed": checked["passed"],
        "directWin": checked["directWin"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8809, "verify"), *report())
