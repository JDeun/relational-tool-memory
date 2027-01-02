"""Post hoc R8985 breakdown. Do not treat the arithmetic counterfactual as a measured speed."""

import numpy as np
import rtm_repair_memodayservice_data as data


def breakdown(row, pred, choice, target):
    np.testing.assert_array_equal(row["pred"], pred)
    np.testing.assert_array_equal(row["prob"] > 0.5 + 1e-12, choice)
    rt, direct = 1, 2
    changed = choice[rt] != choice[direct]
    other = np.repeat(changed, 4, axis=-1)
    switched = row["early"][rt] != row["early"][direct]
    unchanged = ~(other | switched)
    np.testing.assert_array_equal(pred[rt][unchanged], pred[direct][unchanged])
    hit = (pred == target).astype(np.int64)
    delta = hit[rt] - hit[direct]
    wall = row["wallMs"][rt].sum()
    selection = row["routeMs"][rt].sum()
    shared = row["observeMs"][rt].sum()
    remaining = wall - selection - shared
    if not 0 < remaining <= wall:
        raise ValueError("Setup time outside block")
    n = hit[rt].sum()
    return {
        "differentSource": int(changed.sum()),
        "otherSourceNet": int(delta[other].sum()),
        "otherDepthSameSource": int((~other & switched).sum()),
        "depthNetSameSource": int(delta[~other & switched].sum()),
        "net": int(delta.sum()),
        "routePercent": 100 * selection / wall,
        "setupPercent": 100 * (selection + shared) / wall,
        "noSetupGoodput": 1000 * n / remaining,
        "directGoodput": 1000 * hit[direct].sum() / row["wallMs"][direct].sum(),
    }


def main():
    lock = data.read(8984)
    target = data.labels(data.read(8980)["seeds"])["target"]
    for i, name in enumerate(data.MODELS):
        print(
            name,
            breakdown(data.read(8982 + i), lock["pred"][i], lock["choice"][i], target),
        )


if __name__ == "__main__":
    main()
