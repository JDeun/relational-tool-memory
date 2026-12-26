"""R6883. Score frozen mention binding with paired tool-level uncertainty."""

import numpy as np
import rtm_repair_binding_data as src
from rtm_repair_focus_tools import FAMILIES

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6883, "score")
LOCK = "6684e02e85ccdd4314c3668f154a60484229fe55c0f2043d6a0f55215f5eb287"
COMMIT = "92cd5f4f348f1e12cc0874c7bb742dbf874a78bc"
TOL = 1e-12


def align(prompt, seed=src.SEED):
    """Identify test requests after the freeze, checking all four displays."""
    from rtm_repair_binding_en import EN
    from rtm_repair_binding_ko import KO

    if prompt.shape != (48, 2, 2):
        raise ValueError("Expected 48 test requests in four presentations")
    lookup = {}
    for pos, displays in enumerate(prompt):
        titles = set()
        for text in displays.flat:
            lines = text.split("\n")
            if len(lines) != 6:
                raise ValueError("Unexpected binding prompt")
            titles.add(lines[3])
        if len(titles) != 1:
            raise ValueError("Inconsistent request across presentations")
        title = titles.pop()
        if title in lookup:
            raise ValueError("Duplicate request")
        lookup[title] = pos
    pairs = np.empty((6, 2, 2, 2), dtype=int)
    for a, b, c, d in np.ndindex(pairs.shape):
        title = FAMILIES[a] + " update. " + (EN, KO)[b][a][c][d]
        if title not in lookup:
            raise ValueError("Unknown request text")
        pairs[a, b, c, d] = lookup[title]
    order = np.random.default_rng(seed).permutation(48)
    if not np.array_equal(pairs.ravel()[order], np.arange(48)):
        raise ValueError("Test permutation changed")
    return pairs


def hits(margin):
    """Half credit for a tie, with the sign already oriented to the label."""
    return np.where(abs(margin) <= TOL, 0.5, (margin > 0).astype(float))


def bootstrap(tool_rate):
    """Pair all readers and models under all 6^6 ordered tool resamples."""
    draw = np.indices((6,) * 6, dtype=np.int8).reshape(6, -1).T
    delta = tool_rate[:, :1] - tool_rate[:, 1:]
    gap = delta[..., draw].mean(-1)
    # Identify the strongest competitor anew for each model and draw.
    return np.quantile(gap.min(axis=1), [0.025, 0.975], axis=-1)


def grade(score, pairs, wrong, restored):
    if (
        score.shape != (2, 6, 48)
        or wrong.shape != (2, 48)
        or restored.shape != (2, 48)
        or any(
            x.dtype.kind not in "iuf" or not np.isfinite(x).all()
            for x in (score, wrong, restored)
        )
        or pairs.shape != (6, 2, 2, 2)
        or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Invalid predictions or paired request indices")
    if not np.array_equal(score[:, 0], restored):
        raise ValueError("Corrected score differs from original score")
    score = score.astype(np.float64, copy=False)
    label = np.empty(48, int)
    label[pairs] = [1, -1]
    hit = hits(score * label)
    rate = hit.mean(-1)
    tool_rate = hit[..., pairs].mean((-1, -2, -3))
    # Direction is a separate diagnostic. Never use it to set a ticket's sign.
    pair_hit = hits(score[..., pairs[..., 0]] - score[..., pairs[..., 1]])
    gap = rate[:, 0] - rate[:, 1:].max(-1)
    interval = bootstrap(tool_rate)
    passed = (rate[:, 0] >= 0.60) & (gap >= 0.01 - TOL) & (interval[0] > 0)
    return {
        "pairs": pairs,
        "hit": hit,
        "rate": rate,
        "toolRate": tool_rate,
        "languageRate": hit[..., pairs].mean((-1, -2, -4)),
        "pairHit": pair_hit,
        "pairRate": pair_hit.mean((-1, -2, -3)),
        "wrongRate": hits(wrong * label).mean(-1),
        "restoredRate": hits(restored * label).mean(-1),
        "restored": np.asarray(True),
        "disagreement": (hit != hit[:, :1]).sum(-1),
        "best": 1 + rate[:, 1:].argmax(-1),
        "gap": gap,
        "interval": interval,
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
        "predictions": np.stack(
            [rate[:, 0] > rate[:, 3], rate[:, 0] - rate[:, 1] < 0.01 - TOL], axis=-1
        ),
    }


def report():
    if PINS[6882] != LOCK:
        raise ValueError("Wrong binding policy lock")
    policy = io.load(src.file(6882, "policy"), LOCK)
    prompt = io.load(src.file(6879, "data"), PINS[6879])["prompt"]
    if prompt.shape != (96, 2, 2) or tuple(src.READERS) != (
        "internal",
        "tangent",
        "unpaired",
        "off",
        "placebo",
        "lexical",
    ):
        raise ValueError("Unexpected training and test split or reader order")
    pairs = align(prompt[48:], src.SEED)
    return {
        "run": 6883,
        "registration": REG,
        "sources": [PINS[n] for n in (6879, 6882)],
        "freeze": LOCK,
        "commit": COMMIT,
        "models": src.MODELS,
        "readers": src.READERS,
        "draws": 6**6,
        "layout": (
            "Hits by model, reader and ticket. Pair direction uses score for first "
            "feature priority minus score for second, indexed by tool, language "
            "and mention order. Ties earn half. Gap compares internal with best "
            "control, reselected on all ordered resamples of six tools. Predictions "
            "check a gain over off and less than one point over tangent."
        ),
    }, grade(policy["score"], pairs, policy["wrongScore"], policy["restoredScore"])


if __name__ == "__main__":
    io.save(DEST, *report())
