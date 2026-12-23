"""R8718. Separate joint corrections determined by agreement from model choices."""

import numpy as np
import rtm_repair_memodayattribution_data as data
from rtm_repair_memodaystatus_check import _decode


def report():
    x, obs = data.co.read(8713), data.co.read(8714)
    a = data.read(8717)
    ep = data.prior.read(8703)
    grid = _decode(ep).reshape(32, 4)
    raw = x["received"]
    code = x["flags"].astype(int) @ np.array([2, 1])
    base = code ^ (3 * (raw == x["offers"][None, ..., 1]))
    joint = x["coupled"] & (obs["observed"][0] >= 0) & (obs["observed"][0] != raw[:, 0])
    # The parity of the two signs is independent of delivery polarity.
    parity = np.array([0, 1, 1, 0])
    conflict = parity[code[..., None] ^ grid].astype(bool)
    changed = joint[..., None] & conflict[0] & ~conflict[1]
    determined = ~(conflict[0] & conflict[1])
    np.testing.assert_array_equal(
        a["agreed"], np.broadcast_to(determined, changed.shape)
    )
    response = obs["observed"][0]
    new_a = base[:, 0] ^ (3 * ((response >= 0) & (response != raw[:, 0])))
    new_b = base[:, 1] ^ (3 * joint)
    sole_b = base[:, 1]
    use_b = conflict[0] & ~conflict[1]
    table = obs["prediction"][:, :, data.INDEX]
    target = data.co.read(8715)["target"][data.prior.permutation()]
    counter = []
    for pred, second in ((a["sole"], sole_b), (table, new_b)):
        choice = np.where(use_b, second[..., None], new_a[..., None]) ^ grid
        direct = ep["dates"][np.arange(32)[:, None], choice // 2]
        np.testing.assert_array_equal(
            pred[:, :, 4], np.broadcast_to(direct, pred[:, :, 4].shape)
        )
        alternative = np.where(determined, direct, pred)
        counter.append((pred != alternative).sum((-3, -2, -1)))
    np.testing.assert_array_equal(a["skipChanges"], counter[1])
    mismatch = ((table != a["sole"]) != changed).sum((-3, -2, -1))
    gain = (table == target) & (a["sole"] != target)
    loss = (table != target) & (a["sole"] == target)
    for k, v in (("fixed", gain), ("broken", loss)):
        np.testing.assert_array_equal(a[k], v.sum((-3, -2, -1)))
    indices = [0, 2, 3, 4, 5]
    invariant = (
        not mismatch[:, :, indices].any()
        and not np.stack(counter)[:, :, :, indices].any()
    )
    for result in (gain, loss):
        ref = result[0, 0, 0]
        invariant = invariant and np.all(result[:, :, indices] == ref)
    return {
        "run": 8718,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8713, 8714, 8715, 8717)],
        "arms": data.ARMS,
        "layout": "The matched linear control can violate agreement and is characterized separately. All other outputs checked for identical changed rows and correctness transitions.",
    }, {
        "invariant": np.asarray(invariant),
        "decisionMismatch": mismatch,
        "changed": changed.sum((-3, -2, -1)),
        "skipChanges": np.stack(counter),
        "agreedCount": a["agreed"].sum((-3, -2, -1)),
        "fixed": a["fixed"][0, 0, 0],
        "broken": a["broken"][0, 0, 0],
    }


if __name__ == "__main__":
    data.io.save(data.file(8718, "verify"), *report())
