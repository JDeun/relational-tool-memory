"""R9079. Both tenants must act correctly, not just act differently."""

import numpy as np
import rtm_repair_memodaytenantflip_data as data


def grade(pol, g, truth):
    pred = pol["pred"]
    if (
        pred.shape != (3, 7, 2, 64, 4)
        or truth.shape != (64, 4)
        or not np.isin(pred, [0, 1]).all()
    ):
        raise ValueError("Counterfactuals incomplete")
    target = pol["direction"][0, :, :, None] * (2 * truth - 1) > 0
    np.testing.assert_array_equal(target[0], ~target[1])
    right = pred == target
    both = right.all(2).sum((-1, -2))
    flipped = (pred[:, :, 0] != pred[:, :, 1]).sum((-1, -2))
    counts = right.reshape(3, 7, 2, 32, 8).sum((2, 4))
    hits = counts.sum(-1)
    delta = counts[:, 1:2] - counts
    draw = np.random.default_rng(907905).integers(32, size=(4096, 32))
    ci = np.moveaxis(
        np.quantile(delta[..., draw].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    restored = np.array_equal(pol["scores"][0], pol["scores"][2])
    return {
        "hits": hits,
        "both": both,
        "flipped": flipped,
        "ci": ci,
        "damagedHits": right[:, :, :, pol["damage"], :].sum((-1, -2, -3)),
        "useful": np.asarray(
            both[0, 1] >= 160
            and hits[0, 1] - hits[0, 0] >= 64
            and ci[0, 0, 0] > 0
            and restored
        ),
        "unique": np.asarray(
            np.all((hits[0, 1] - hits[0, 3:] >= 8) & (ci[0, 3:, 0] > 0))
        ),
        "preserved": np.asarray(
            g[:, 1].mean() <= 0.02 and (g[:, 2] != g[:, 3]).sum() <= 1
        ),
    }


def report():
    return {
        "run": 9079,
        "registration": data.REG,
        "seed": 907905,
        "sources": [data.PINS[n] for n in (9075, 9077, 9078)],
        "arms": data.ARMS,
        "layout": "Paired by 32 policies. Both tenants share the question, report and prefix, require opposite actions, and are resampled together.",
    }, grade(data.read(9078), data.read(9077)["general"], data.labels())


if __name__ == "__main__":
    data.io.save(data.file(9079, "score"), *report())
