"""R3372. Verify matched exposure, causal feature construction and held-out scores."""

import numpy as np
import rtm_carry_online_budget_cause_score as trial

study = trial.study
data = trial.data
PATH = data.root / "rtm-autoresearch-3372-cause-score.json"


def check_inputs():
    d, docs = trial.validate()
    first, refresh = docs
    cause = first["cause"]
    # Check the earlier six trials directly against the uncompressed
    # schedule-independent features observed at the sixth step.
    receipt = study.fit.request.receipt
    for j, n in enumerate(receipt.RUNS):
        old, _, _, _ = receipt.inputs(n)
        state = old["x"][:, :, 5, 1]
        np.testing.assert_array_equal(cause[j, 0], state[..., [2, 3, 1]])
    with np.load(data.fit.seal.data.PATH) as f:
        np.testing.assert_array_equal(cause[6, 0], f["x"][:, :, 5, 1][..., [2, 3, 1]])
    # An in-place replacement of the mean by a cause mass would leak into
    # the second write. Rebuild the change explicitly from both branches.
    original = first["unique"][first["index"]].reshape(2, 2, 256, 9, 2, 8)
    i, t, h, p = refresh["positions"]
    again = refresh["unique"][refresh["index"]].reshape(-1, 2, 8)
    np.testing.assert_array_equal(again[:, 0], original[i, t, h, p, 0])
    assert np.all(d["nextStep"][i + 5, h] > d["arrival"][i + 5, h])
    for rows in (original, again):
        e, p0, p1 = np.moveaxis(rows[..., 0, 1:4], -1, 0)
        mean = e * p1 + (1 - e) * p0
        np.testing.assert_allclose(
            rows[..., 1, 7], rows[..., 1, 2] - mean, atol=1e-15, rtol=0
        )
    print("source masses", cause[:, 0].shape, "refreshed inputs", len(i))


if __name__ == "__main__":
    check_inputs()
    trial.checks.audit(PATH, study.output, study.paths(data.root), trial.REF)
