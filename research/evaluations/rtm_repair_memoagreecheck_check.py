"""R8208. Independently verify single-example retention and direct disagreements."""

import numpy as np
from rtm_repair_memodispute_check import _contrasts, _validate


def _tally(actions, target, mask, group, draw):
    # Compare only the seven unseen states. Disagreements use individual
    # actions, whereas gains and losses require all seven to be correct.
    answers = actions[mask]
    same = answers == target[mask, None]
    perfect = same.reshape(128, 7, 34).all(axis=1)
    counts = perfect.sum(axis=0, dtype=np.int64)
    families = np.stack(
        [perfect[group == k].sum(axis=0, dtype=np.int8) for k in range(16)]
    )
    totals = families[draw].sum(axis=(1, 2), dtype=np.int64)
    gaps = _contrasts(totals) / 128
    slot, original, direct = perfect[:, [0, 7, 10]].T
    return {
        "counts": counts,
        "rows": same.sum(axis=0, dtype=np.int64),
        "rescued": np.count_nonzero(slot & ~original),
        "lost": np.count_nonzero(original & ~slot),
        "disagreed": np.count_nonzero(answers[:, 0] != answers[:, 10]),
        "fixedDirect": np.count_nonzero(slot & ~direct),
        "harmedDirect": np.count_nonzero(direct & ~slot),
        "delta": _contrasts(counts) / 128,
        "interval": np.percentile(gaps, [2.5, 97.5], axis=0).T,
    }


def check(actions, target, keep, group, restored, general, score):
    """Audit both models against the registered bootstrap and retention gates."""
    _validate(actions, target, keep, group, restored, general)
    draw = np.random.default_rng(820304).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    rows = [_tally(actions[j], target, keep[j], group, draw) for j in (0, 1)]
    result = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    counts = result["counts"]
    leads = _contrasts(counts)
    passed = (leads >= [8, 8, 8, 2, 2, 2, 2]) & (result["interval"][..., 0] > 0)
    result["improved"] = passed[:, :2].all(axis=1) & (result["lost"] == 0)
    result["repair"] = passed[:, 2] & restored & general
    result["internal"] = (
        result["improved"]
        & result["repair"]
        & passed[:, 3:].all(axis=1)
        & (counts[:, 0] > counts[:, 3])
        & (counts[:, 0] > counts[:, 4])
    )
    for name, expected in result.items():
        observed = np.asarray(score[name])
        kinds = "iu" if expected.dtype.kind == "i" else expected.dtype.kind
        if observed.shape != expected.shape or observed.dtype.kind not in kinds:
            raise AssertionError(f"Unexpected shape or dtype for {name}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                observed, expected, rtol=0, atol=1e-12, err_msg=name
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=name)
    return result
