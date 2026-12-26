"""R9421. Estimate first versus subsequent cost with paired process resampling."""

import numpy as np
import rtm_repair_memodayrestart_measure as m


def evaluate(r, seed=942101):
    prep = r["prep"] / 1000
    long = (r["prep"][:, 0, 2, 0] >= 10_000_000).sum()
    sample = np.random.default_rng(seed).integers(32, size=(4096, 32))
    freq = np.stack([np.bincount(row, minlength=32) for row in sample])
    values = []
    for segment in (slice(0, 1), slice(1, 4)):
        setup = prep[:, segment]
        elapsed = r["wall"][:, segment] / 1000
        processor = r["cpu"][:, segment] / 1000
        response = np.stack((elapsed.mean((2, 3)), processor.mean((2, 3))), axis=-1)
        shared = np.repeat(setup[:, :, :1], 4, axis=2)
        shared[:, :, 2:] += setup[:, :, 1:]
        per = (response + shared / 30).mean(1)
        wall = per[..., 0]
        point = wall.mean(0)
        draws = freq @ wall
        interval = np.quantile(
            draws[:, 3, None] / draws[:, :3], [0.025, 0.975], axis=0
        ).T
        fraction = point[3] / point[:3]
        limit = np.array([1.25, 0.5])
        within = (fraction[[0, 2]] <= limit).all() and (
            interval[[0, 2], 1] <= limit
        ).all()
        values.append(
            {
                "setup": setup.mean((0, 1)),
                "p50": np.median(setup, axis=(0, 1)),
                "lookup": response.mean((0, 1)),
                "p95": np.quantile(elapsed.reshape(-1, 4), 0.95, axis=0),
                "cost": per.mean(0),
                "ratio": fraction,
                "interval": interval,
                "budget": np.asarray(within),
            }
        )
    return {k: np.stack([v[k] for v in values]) for k in values[0]} | {
        "long": np.asarray(long),
        "repeat": np.asarray(long >= 16),
    }


def report():
    return {
        "run": 9421,
        "registration": m.REG,
        "sources": [m.PINS[9420]],
        "seed": 942101,
        "layout": "First and next three histories. Prep and query in wall and CPU us. Cost includes shared and extra preparation per 30 uses. Ratio of mean times vs original new, mirror and full new. Long counts workers where the first compact preparation took at least 10 ms.",
    }, evaluate(m.read(9420))


if __name__ == "__main__":
    m.io.save(m.file(9421, "score"), *report())
