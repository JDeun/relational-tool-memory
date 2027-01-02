"""R8650. Independent diagnostic action and exhaustive within-batch oracle replay."""

from itertools import combinations

import numpy as np
import rtm_repair_memodayprobe_data as data
from rtm_repair_memodayboth_grade import recount
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodayprobe_audit import check


def exhaustive(raw, target, first):
    # Explicitly try all 28 allowed pairs in each batch. No access during selection.
    prize = []
    for i, r in enumerate(raw):
        full = r["values"].argmax(-1)[
            np.arange(3)[:, None, None], np.arange(512)[:, None], target
        ]
        hits = (first[i] == target).sum(-1).reshape(3, 64, 8)
        delta = (full == target).sum(-1).reshape(3, 64, 8) - hits
        best = np.maximum.reduce(
            [delta[:, :, a] + delta[:, :, b] for a, b in combinations(range(8), 2)]
        )
        prize.append((hits.sum((1, 2)) + best.sum(1)) / target.size)
    return np.stack(prize)


def report():
    public, ep = data.prior.read(8641), data.prior.read(8642)
    from rtm_repair_memodayboth_cases import TEST

    ids = {t: i for i, t in enumerate(data.prior.render(TEST)["prompts"])}
    perm = np.array([ids[t] for t in public["prompts"]])
    pairs = _recover(ep, "test")
    raw = [data.prior.read(n) for n in (8643, 8644)]
    first = data.prior.read(8645)["prediction"]
    mask = data.read(8648)["mask"]
    result = data.read(8649)
    pred = check(raw, ep, perm, mask, result)
    np.testing.assert_array_equal(pred, result["prediction"])
    grade = recount(pred[:, :, :, perm.argsort()], pairs)
    for key, x in grade.items():
        np.testing.assert_allclose(x, result[key], atol=1e-10, rtol=0, err_msg=key)
    target = grade["target"][perm]
    oracle = exhaustive(raw, target, first[:, :, 0])
    np.testing.assert_array_equal(oracle, result["oracle"])
    if (oracle < grade["bySeed"][:, :, 0, :4].max(-1)).any():
        raise ValueError("Feasible selection above oracle")
    for j in range(6):
        initial = first[:, :, 0 if j < 4 else 2]
        changed = pred[:, :, j] != initial
        if (changed & ~mask[:, :, j, :, None]).any():
            raise ValueError("Unqueried rows were overwritten")
        for key, test in (
            ("fixed", pred[:, :, j] == target),
            ("broken", initial == target),
        ):
            np.testing.assert_array_equal(
                (changed & test).sum((2, 3)), result[key][:, :, j]
            )
    lost = np.count_nonzero(mask[:, :, 1] & ~mask[:, :, 0], axis=-1)
    np.testing.assert_array_equal(lost, result["replaced"])
    lower = grade["interval"][..., 0]
    wins = (
        (grade["delta"][:, 0] >= 0.02)
        & (lower[:, 0] > 0)
        & (lower[:, 1] > -0.02)
        & (lower[:, 2] > -0.02)
    )
    np.testing.assert_array_equal(wins, result["passed"])
    np.testing.assert_array_equal(result["better"], wins[:, 0] & wins[:, 1])
    np.testing.assert_array_equal(result["direct"], wins[:, 3] & wins[:, 4])
    valid = data.prior.read(8647)["valid"]
    return {
        "run": 8650,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8641, 8642, 8643, 8644, 8645, 8647, 8648, 8649)
        ],
        "layout": "Reconstructed the probes using rank comparisons and all pairs of admissible actions.",
    }, {
        "verified": valid,
        "ordering": valid & result["better"],
        "againstDirect": valid & result["direct"],
        "shortfall": oracle - grade["bySeed"][:, :, 0, 0],
    }


if __name__ == "__main__":
    data.io.save(data.file(8650, "verify"), *report())
