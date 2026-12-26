"""R9626. Reconstruct source and global cause from the R9618 observations."""

from math import prod

import numpy as np
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodayresolve_verify import reconstruct
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate

eq = np.testing.assert_array_equal


def _cause(counts):
    # Per-site numerators for matching the old report, disagreeing, two
    # matches, a split in either order, and two disagreements. All omitted
    # powers of 32 cancel. A split has the same weight in either order.
    def evidence(q, e):
        old, reliable = 32 - q, 32 - e
        mass = (
            old * reliable + q * e,
            old * e + q * reliable,
            old * reliable**2 + q * e**2,
            32 * reliable * e,
            old * e**2 + q * reliable**2,
        )
        return prod(m**n for m, n in zip(mass, counts, strict=True))

    cache, change = evidence(1, 12), evidence(12, 1)
    return 2 if cache == change else int(change > cache)


def infer(groups):
    """One independent-error inference for each transcript, repeated at all sites."""
    if (
        groups.ndim < 1
        or groups.shape[-1] != 32
        or groups.dtype.kind not in "iu"
        or not np.isin(groups, np.arange(6)).all()
    ):
        raise ValueError("Expected 32 integer evidence classes in 0..5")
    counts = np.stack([(groups == k).sum(-1) for k in range(1, 6)], -1)
    if (counts @ np.array([1, 1, 2, 2, 2]) > 8).any():
        raise ValueError("Exceeded eight observations")
    # Python integers keep all products exact even for eight distinct sites.
    states, index = np.unique(counts.reshape(-1, 5), axis=0, return_inverse=True)
    codes = np.array([_cause(row) for row in states.tolist()], np.uint8)
    return np.broadcast_to(codes[index].reshape(*groups.shape[:-1], 1), groups.shape)


def replay(bank):
    """Audit all five policies, then extract DP directions without truth labels."""
    for key, expected in generate(history.read(9329)["route"], 961801).items():
        eq(bank[key], expected)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    shape = (512, 2, 2, 4, 5)
    rng = np.random.default_rng(945401)
    eq(
        bank["schedule"],
        np.stack([rng.permutation(5) for _ in range(512 * 16)]).reshape(shape),
    )
    for key, size in (("ns", (*shape, 2)), ("build", ()), ("pages", (2,))):
        values = bank[key]
        if values.shape != size or values.dtype.kind not in "iu" or (values <= 0).any():
            raise ValueError("Invalid SQLite timing or storage")
    audit(bank, bank)
    dp = [bank[k][..., 4, :] for k in ("prob", "site", "copy", "reply")]
    decisions, groups = reconstruct(bank["old"], *dp)
    ticks, prior = (decisions[[0, 2]] // 4).astype(np.uint8)
    cause = infer(groups)
    for values in (*dp, groups, ticks, cause, prior):
        eq(values[..., :2, :], values[..., 2:, :])
    return ticks, cause, prior
