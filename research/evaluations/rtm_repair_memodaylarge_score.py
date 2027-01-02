"""R9142. Paired inference by layout and exact versus observed risk decomposition."""

import numpy as np
import rtm_repair_memodaylarge_data as data
import rtm_repair_memodayreflect_data as src
from rtm_repair_memodaylarge_exact import expected
from rtm_repair_memodayreflect_fit import labels


def actions(mistakes, clean):
    """Expected hits per 512 actions using actual errors per original site."""
    return clean.sum(1) + mistakes.astype(float) @ (16 - 2 * clean).T / 64


def contrasts(summary, hits):
    error, _, cost = np.moveaxis(summary, -1, 0)
    return np.stack(
        [
            cost[..., 0] - cost[..., 4],
            cost[..., 1] - cost[..., 4],
            error[..., 2] - error[..., 1],
            hits[..., 4, 0] - hits[..., 0, 0],
        ],
        axis=-1,
    )


def summary(raw):
    e = raw["errors"].mean(axis=2)
    rate = np.zeros_like(e)
    rate[..., 1:] = (raw["extra"] >= 0).mean(axis=2)
    return np.stack([e, rate, e + rate / 2], axis=-1)


def intervals(values):
    rng = np.random.default_rng(914205)
    blocks = []
    for _ in range(64):
        ix = rng.integers(len(values), size=(64, len(values)))
        blocks.append(values[ix].mean(1))
    return np.quantile(np.concatenate(blocks), [0.025, 0.975], axis=0).T


def grade(raw, clean, exact, prior):
    per_layout = summary(raw)
    hits = actions(raw["by_site"], clean)
    diffs = contrasts(per_layout, hits)
    primary = diffs[:, :3].mean(1)
    point = primary.mean(0)
    ci = intervals(primary)
    passing = (point >= np.array([0.05, 0.05, 0.05, 2])) & (ci[:, 0] > 0)
    rate = per_layout[:, :3, 4, 1].mean()
    old = prior["cost"].mean((0, 2))
    groups = primary.reshape(-1, 16, 4).mean(1)
    theory = exact[:, 0, 2] - exact[:, 4, 2]
    return {
        "exact": exact,
        "old": old[:, 0] - old[:, 4],
        "summary": per_layout.mean(0),
        "hits": hits.mean(0),
        "point": point,
        "ci": ci,
        "batches": groups,
        "tail": np.asarray((groups[:, 0] <= prior["point"][0]).sum()),
        "close": np.asarray(abs(point[0] - theory.mean()) <= 0.02),
        "selective": np.asarray(passing[0] and passing[1] and rate <= 0.75),
        "targeted": np.asarray(passing[2]),
        "action": np.asarray(passing[3]),
    }


def report():
    exact = expected(data.prev.table.read(9128), data.prev.read(9134))
    prior = data.prev.read(9136)
    np.testing.assert_allclose(exact.mean(0).T, prior["prior"], atol=1e-10, rtol=0)
    clean = src.read(9122)["hits"]
    ref = src.read(9121)
    actual = (ref["direction"][0, :, :, None] > 0) == labels()
    by_site = (ref["pred"][0, [0, 7, 6]] == actual).reshape(3, 2, 32, 8).sum((1, 3))
    np.testing.assert_array_equal(by_site.sum(1), clean[0, [0, 7, 6]])
    return {
        "run": 9142,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9122, 9128, 9134, 9136, 9141)],
        "arms": data.prev.ARMS,
        "seed": 914205,
        "layout": "Regime by arm by [wrong sites, ninth-read rate, loss]. Hits per 512: internal, direct 17, direct 16. Primary contrasts match R9136. Batches pool consecutive sets of 16 histories. Tail counts batches no better than the original cost saving versus stopping.",
    }, grade(data.read(9141), by_site, exact, prior)


if __name__ == "__main__":
    data.io.save(data.file(9142, "score"), *report())
