"""R9050. Can a restart avoid damage after a change of partition?"""

import numpy as np
import rtm_repair_memodaysignreset_data as data
import rtm_repair_memodaysignshift_sql as sql


def truth():
    b = np.empty((4, 48, 2, 128, 8), np.int64)
    for r, j in np.ndindex(4, 48):
        seed = data.seed(j)
        hidden = sql.hidden(
            128, seed + 100 * (r + 1) + 12, *data.RATES[r], *data.structure(seed, r)
        )
        with sql.Service(hidden) as db:
            _, report = db.observe()
            b[r, j] = (report ^ db.truth())[..., 0]
    return b


def summarize(pred, target):
    if pred.shape != (4, 48, 6, 2, 128, 8) or target.shape != (4, 48, 2, 128, 8):
        raise ValueError("Missing responses")
    pair = (pred == target[:, :, None]).mean((3, 4, 5)) * 64
    gap = pair[:, :, :1] - pair
    delta = gap.mean(1)
    ix = np.random.default_rng(905005).integers(48, size=(4096, 48))
    ci = np.moveaxis(np.quantile(gap[:, ix].mean(2), [0.025, 0.975], axis=1), 0, -1)
    passed = (
        delta[2, 1] >= 0.75
        and ci[2, 1, 0] > 0
        and (delta[:2, 1] >= -0.25).all()
        and delta[2, 2] >= -0.25
    )
    strong = passed and delta[2, 4] >= 0.5 and ci[2, 4, 0] > 0
    return {
        "hits": pair.mean(1),
        "delta": delta,
        "ci": ci,
        "passed": np.asarray(passed),
        "strong": np.asarray(strong),
    }


def report():
    return {
        "run": 9050,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9047, 9049)],
        "seed": 905005,
        "arms": data.ARMS,
        "layout": "Mean correct per 64, paired differences and percentile intervals on 48 unseen structures.",
    }, summarize(data.read(9049)["pred"], truth())


if __name__ == "__main__":
    data.io.save(data.file(9050, "score"), *report())
