"""Combine paired endpoint predictions with ground truth only after both seals."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_modulate import ARMS, REG, RULES, project

BANK = "1d8903cd6ca44e6c5fa652e9357cd35ceafb3f8846a7bfcc177bd07bd860bb83"
CONTRASTS = ((4, 6), (2, 6), *((5, j) for j in range(6)))


def intervals(values):
    """values are paired per-history differences, in counts per 32."""
    n = values.shape[1]
    rng = np.random.default_rng(976105)
    indices = rng.integers(n, size=(4096, n))
    replicates = np.empty((4096, 8, 3))
    for start in range(0, 4096, 64):
        rows = slice(start, start + 64)
        replicates[rows] = values[:, indices[rows], :].mean(axis=2).transpose(1, 0, 2)

    def bounds(x):
        return np.moveaxis(np.quantile(x, [0.025, 0.975], axis=0), 0, -1)

    return bounds(replicates), bounds(replicates[:, 2:].min(1))


def evaluate(seal, truth, constant, flipped, layout):
    n = len(truth)
    pred = seal["pred"]
    index = seal["index"]
    if (
        pred.shape != (7, 7, n, 3, 2, 4, 2, 32)
        or pred.dtype != np.bool_
        or not n
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, [-1, 1]).all()
    ):
        raise ValueError("Invalid paired worlds")
    np.testing.assert_array_equal(pred[..., :2, :, :], pred[..., 2:, :, :])
    np.testing.assert_array_equal(np.sort(index), np.arange(32))
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    number = layout.ravel()[index]
    ctx = number // 4
    kind = number // 2 % 2
    lang = number % 2
    actual = (truth[:, :, None, :] < 0) ^ np.array([False, True])[:, None]
    target = np.where(kind == 0, actual == flipped[ctx, 0], constant[ctx] == 0)
    right = pred == target[:, None, :, None, :, :]
    # Sum physical sites, retaining a paired sample for each history.
    per = right.sum(axis=-1).mean(axis=(4, 6))
    mean = per.mean(2)

    def parts(mask):
        return np.stack(
            [right[..., mask == k].sum(-1).mean((2, 4, 6)) for k in range(2)], axis=-1
        )

    by_type = parts(kind)
    language = parts(lang)
    np.testing.assert_array_equal(mean, by_type.sum(-1))
    np.testing.assert_array_equal(mean, language.sum(-1))
    np.testing.assert_array_equal(mean[..., :2], mean[..., 2:])
    diff = np.stack([per[5, 6, ..., 1] - per[i, j, ..., 1] for i, j in CONTRASTS])
    delta = diff.mean(1)
    ci, minimum = intervals(diff)
    candidate = right[5, 6, :, :, :, 1]
    rescued, harmed = [np.zeros((8, 3, 2)) for _ in range(2)]
    for row, (i, j) in enumerate(CONTRASTS):
        comparator = right[i, j, :, :, :, 1]
        for k in range(2):
            for summary, direction in (
                (rescued, candidate & ~comparator),
                (harmed, comparator & ~candidate),
            ):
                summary[row, :, k] = direction[..., kind == k].sum(-1).mean((0, 2, 3))
    type_delta = rescued - harmed
    np.testing.assert_array_equal(type_delta.sum(-1), delta)
    passed = (
        (ci[:, 1, 0] > 0)
        & (delta[:, 1] > 0)
        & (delta.min(1) >= 0)
        & (type_delta[:, :, 1].min(1) >= -0.25)
    )
    return {
        "mean": mean,
        "byType": by_type,
        "language": language,
        "delta": delta,
        "ci": ci,
        "typeDelta": type_delta,
        "rescued": rescued,
        "harmed": harmed,
        "passed": passed,
        "minCI": minimum,
        "improved": passed[:2].all(),
        "internal": passed.all(),
    }


def load_sealed(folder, digest, source):
    path = folder / "seal.json"
    seal = io.load(path, digest)
    info = json.loads(path.read_text())
    if (
        info["registration"] != REG
        or info["rules"] != list(RULES)
        or info["arms"] != list(ARMS)
        or info["sources"][0] != BANK
    ):
        raise ValueError("Wrong seal")
    bank = io.load(folder / "measure.json", BANK)
    raw = io.load(source / "pair.json", info["sources"][1])
    regenerated = project(raw["scores"], bank["old"], bank["prob"][..., 0, :])
    for key in regenerated:
        np.testing.assert_array_equal(seal[key], regenerated[key], strict=True)
    return bank, raw, seal


def report(folder, digest, source):
    from rtm_repair_memodaydory_pair import design

    bank, _, seal = load_sealed(folder, digest, source)
    scores = evaluate(seal, bank["truth"], *design())
    return {
        "seal": digest,
        "rules": RULES,
        "arms": ARMS,
        "bootstrap": 976105,
        "contrasts": [[RULES[i], ARMS[j]] for i, j in CONTRASTS],
        "layout": "Mean per 32: rule, arm, copy, phase. Last axis byType conflict/invariant, language English/Korean. Delta: stale doubleSoft strongRTM minus listed contrasts, by copy. Intervals conditional on eight fixed contexts.",
        "metrics": {k: v.tolist() for k, v in scores.items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])),
            sort_keys=True,
            allow_nan=False,
        )
    )
