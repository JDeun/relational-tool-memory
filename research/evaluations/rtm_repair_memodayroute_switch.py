"""Post-hoc one-step analysis of a complementary, unannounced tool swap."""

import numpy as np
from rtm_repair_memodayroute_grade import ROUTES


def potential(previous, selected_tool, *, bad=0.02, hazard=0.04):
    """Hold the old state, query and action fixed. Integrate over the reply coin."""
    previous, selected_tool = map(np.asarray, (previous, selected_tool))
    if (
        previous.shape != selected_tool.shape
        or not np.isin(previous, [0, 1]).all()
        or not np.isin(selected_tool, [0, 1]).all()
        or not 0 <= bad <= 0.5
        or not 0 <= hazard <= 1
    ):
        raise ValueError("Expected paired binary states and actions")
    stay = np.where(previous == selected_tool, 1 - bad, bad)
    swap = np.where((1 - previous) == selected_tool, 1 - bad, bad)
    np.testing.assert_allclose(stay + swap, 1, atol=1e-15, rtol=0)
    return np.stack([stay, swap, (1 - hazard) * stay + hazard * swap], axis=-1)


def report():
    import rtm_repair_memodayroute_data as data

    seed, streams, length, *_ = data.TEST
    selected = data.read(8511)["selected"][0].reshape(-1, 4, length)
    if not (selected.sum(axis=1) == 1).all():
        raise AssertionError("Invalid selection schedule")
    route = data.read(8512)["route"]
    rows = (np.arange(streams * length).reshape(selected.shape) * selected).sum(1)
    rng = np.random.default_rng(seed + 2)
    initial = rng.integers(2, size=streams // 4)
    flips = rng.random((streams // 4, length - 1)) < 0.04
    states = np.column_stack((initial, flips)).cumsum(1) % 2
    fresh = data.read(8516)["freshCounts"]
    # Check the same hidden draws against all three frozen branch totals.
    uniforms = rng.random((2, streams * length))
    estimates = []
    for j, actions in enumerate(route[:, rows]):
        realised = uniforms[actions, rows] >= np.where(actions == states, 0.02, 0.98)
        np.testing.assert_equal(realised.sum(), fresh[j])
        # Every one of the 32 * 63 opportunities has two possible worlds.
        # Only the current step changes. This is not a multistep policy replay.
        estimates.append(potential(states[:, :-1], actions[:, 1:]).mean(axis=(0, 1)))
    return np.stack(estimates)


if __name__ == "__main__":
    print("policy,stay,swap,hazard_average")
    for name, row in zip(ROUTES, report(), strict=True):
        print(name, *row, sep=",")
