"""R9165. Replay actual and inferred policy changes under the current demand."""

import numpy as np
import rtm_repair_memodaydemand_data as data
import rtm_repair_memodayninth_data as old
import rtm_repair_memodayquerysign_data as source
from rtm_repair_memodaydemand_trace import verify_trace


def _replay(ref, labels, change, decision, weight):
    signs = ref["direction"][0]
    answers = ref["pred"][0]
    if (
        labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or signs.shape != (2, 64)
        or not np.isin(signs, (-1, 1)).all()
        or not np.array_equal(signs[0], -signs[1])
        or answers.shape != (9, 2, 64, 4)
        or not np.isin(answers, (0, 1)).all()
    ):
        raise ValueError("Expected binary responses and opposite tenant directions")

    total = np.zeros((64, 4, 5, 9), dtype=np.int64)
    for actual, inferred in np.ndindex(2, 2):
        # Truth depends on the real change. The response comes from the
        # opposite tenant's measured branch only when the inspector says so.
        positive = (signs > 0) ^ bool(actual)
        target = positive[..., None] == labels
        selected = answers[:, ::-1] if inferred else answers
        correct = (selected == target).reshape(9, 2, 32, 2, 4)
        by_site = correct.sum(axis=(1, 3, 4)).T
        # Count maps in each of the four combinations at each physical site.
        maps = ((change[..., None, :] == actual) & (decision == inferred)).sum(axis=2)
        total += (maps * weight[:, None, None, :]) @ by_site
    # 64 maps per layout, with 64 demand units representing 32 sites.
    return total / (64 * 2)


def _intervals(layouts):
    draws = np.random.default_rng(916405).integers(64, size=(4096, 64))
    multiplicity = np.stack([np.bincount(row, minlength=64) for row in draws])
    samples = np.sort(multiplicity @ layouts / 64, axis=0)
    bounds = []
    for q in (1, 39):
        i, r = divmod(q * (len(samples) - 1), 40)
        bounds.append(((40 - r) * samples[i] + r * samples[i + 1]) / 40)
    return np.stack(bounds, axis=-1)


def check(obs, ref, labels, score):
    change, decision = obs["change"], obs["decision"]
    weights = obs["weight"]
    if (
        weights.shape != (64, 2, 32)
        or weights.dtype.kind not in "iu"
        or not np.isin(weights, (1, 9)).all()
        or not np.all(weights.sum(axis=-1) == 64)
        or change.shape != (64, 4, 64, 32)
        or decision.shape != (64, 4, 64, 5, 32)
        or not np.isin(change, (0, 1)).all()
        or not np.isin(decision, (0, 1)).all()
    ):
        raise ValueError("Invalid demand, maps or inspection decisions")
    # All inspectors, including the one using outdated demand to select its
    # ninth site, are evaluated on the same current distribution.
    weight = weights[:, 0].astype(np.int64)
    mismatch = change[..., None, :] != decision
    errors = np.einsum("hrmps,hs->hrmp", mismatch, weight) / 2
    hits = _replay(ref, labels, change, decision, weight)
    per_regime = errors[:, :3].mean(axis=2)
    layouts = np.stack(
        [
            per_regime[..., 1] - per_regime[..., 2],
            per_regime[..., 3] - per_regime[..., 2],
            hits[:, :3, 2, 0] - hits[:, :3, 1, 0],
            per_regime[..., 4] - per_regime[..., 1],
        ],
        axis=-1,
    ).mean(axis=1)
    point = layouts.mean(axis=0)
    ci = _intervals(layouts)
    threshold = np.array(
        [point[0] >= 0.05, point[1] >= 0.02, point[2] >= 1, point[3] > 0.05]
    )
    passed = threshold & (ci[:, 0] > 0)
    for key, expected in (
        ("errors", errors),
        ("hits", hits),
        ("point", point),
        ("ci", ci),
    ):
        if np.shape(score[key]) != expected.shape:
            raise ValueError(f"Unexpected {key} shape")
        np.testing.assert_allclose(
            score[key], expected, rtol=0, atol=1e-10, equal_nan=False, err_msg=key
        )
    if score["passed"].shape != (4,) or score["passed"].dtype.kind != "b":
        raise ValueError("Expected four boolean decisions")
    np.testing.assert_array_equal(score["passed"], passed)
    return {"reproduced": np.array(True), "point": point, "ci": ci, "passed": passed}


def report():
    obs = data.read(9163)
    verify_trace(old.table.read(9128), old.read(9134), data.read(9162), obs)
    result = check(obs, source.read(9159), source.labels(), data.read(9164))
    return {
        "run": 9165,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9128, 9134, 9155, 9159, 9162, 9163, 9164)],
        "layout": "Independent observation, weighted site error and tenant response "
        "replay. Four paired layout contrasts cover uniform and local comparisons, "
        "internal hits, then deterioration from outdated demand.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(9165, "verify"), *report())
