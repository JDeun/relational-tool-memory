"""R8235. Paired action checks before applying the separate selection gate."""

import numpy as np
from rtm_repair_memoagreecheck_check import _tally
from rtm_repair_memodispute_check import _validate


def check(actions, target, keep, group, restored, general, score, *, seed=823004):
    """Verify action-only results. General flags concern disabled writes only."""
    _validate(actions, target, keep, group, restored, general)
    samples = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    samples[:, 1] += 8
    # The seven-state success definition and nearest-direct diagnostics are
    # unchanged. Select the strongest direct reader separately in each draw.
    models = [_tally(actions[j], target, keep[j], group, samples) for j in range(2)]
    result = {k: np.stack([row[k] for row in models]) for k in models[0]}
    counts = result["counts"]
    # No history, no check, wrong reply, previous internal weights, external,
    # disabled writing, then the best of the 24 direct readers.
    minimum = np.array([8, 8, 8, 8, 2, 2, 2])
    passed = (128 * result["delta"] >= minimum) & (result["interval"][..., 0] > 0)
    result["improved"] = passed[:, :2].all(axis=1)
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
                observed, expected, atol=1e-12, rtol=0, err_msg=name
            )
        else:
            np.testing.assert_array_equal(observed, expected, err_msg=name)
    return result
