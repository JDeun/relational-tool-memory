"""Post-hoc disagreement counts. All selections here use truth and are diagnostics only."""

import numpy as np
import rtm_direction_score as score


def disagreement(z, d, u, y):
    z, d, u, y = map(np.asarray, (z, d, u, y))
    if (
        any(t.shape != (48,) for t in (z, d, u, y))
        or not np.isin(y, (0, 1)).all()
        or not np.isfinite([z, d, u]).all()
        or (z == 0).any()
        or (d == 0).any()
    ):
        raise ValueError(
            "Expected 48 tie-free, finite paired scores and binary outcomes"
        )
    truth = y.astype(float) * 2 - 1
    memory = z * truth > 0
    base = d * truth > 0
    return np.array(
        [
            np.sum(memory & base),
            np.sum(memory & ~base),
            np.sum(~memory & base),
            np.sum(~memory & ~base),
            np.sum((u - d) * z > 0),
            np.sum((u - d) * z < 0),
            np.sum(u == d),
        ]
    )


def main():
    v = score.io.load(score.DEST, score.pins[5907])
    p = score.io.load(score.plan.DEST, score.pins[5906])
    print(
        "both correct, only memory correct, only direct correct, both wrong, moved toward memory, away, unchanged"
    )
    for i, name in enumerate(score.plan.p.MODELS):
        z = p["features"][i, 0, 64:]
        d = p["score"][i, 1, 64:]
        u = p["score"][i, 0, 64:]
        row = disagreement(z, d, u, v["truth"][0, 0])
        np.testing.assert_equal(row[:3].sum(), 48 - row[3])
        np.testing.assert_equal(row[4:].sum(), 48)
        np.testing.assert_equal(row[0] + row[2], v["scoreHits"][i, 1].sum())
        cost = v["tool"][i, 0, 1] - v["tool"][i, 0, 7]
        print(
            name,
            row.tolist(),
            "external saving",
            cost.mean(),
            "paired SE",
            cost.std(ddof=1) / np.sqrt(12),
        )


if __name__ == "__main__":
    main()
