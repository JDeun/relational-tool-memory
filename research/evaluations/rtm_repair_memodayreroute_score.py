"""R9059. Keep both languages, the paired policies and repeated reports together."""

import numpy as np
import rtm_repair_memodayreroute_data as data


def score(plan, policy, target):
    pred = policy["pred"]
    if pred.shape != (3, 4, 9, 64, 4) or target.shape != (64, 4):
        raise ValueError("Incomplete responses")
    right = pred == target
    hits = right.sum((-1, -2))
    grouped = right.reshape(3, 4, 9, 32, 8).sum(-1)[..., plan["groups"]].sum(-1)
    delta = grouped[:, :, 1:2] - grouped
    index = np.random.default_rng(905905).integers(16, size=(4096, 16))
    # Limit memory use while resampling.
    ci = np.stack(
        [
            np.quantile(row[index].sum(-1), [0.025, 0.975])
            for row in delta.reshape(-1, 16)
        ]
    ).reshape(3, 4, 9, 2)
    gain = hits[:, :, 1:2] - hits
    wins = (gain >= 4) & (ci[..., 0] > 0)
    damaged = plan["address"][1] != plan["address"][0]
    ids = np.arange(64)[:, None]
    statuses = np.concatenate([policy["initial"][:, None], policy["chosen"]], axis=1)
    paths = np.stack(
        [statuses == ids, (statuses >= 0) & (statuses != ids), statuses < 0], axis=2
    )
    breakdown = np.stack(
        [paths[..., mask, :].sum((-2, -1)) for mask in (damaged, ~damaged)], axis=2
    )
    extra = breakdown[1, 1:, 0] - breakdown[1, :1, 0]
    changed = pred != pred[0]
    restored = np.array_equal(policy["scores"][0], policy["scores"][2])
    return {
        "hits": hits,
        "excludingFerryOne": hits - right[..., 32:34, :].sum((-2, -1)),
        "ci": ci,
        "gain": gain,
        "breakdown": breakdown,
        "extra": extra,
        "correctDisplaced": right[..., damaged, :].sum((-1, -2)),
        "changed": changed.sum((-1, -2)),
        "hitsByLanguage": right.reshape(3, 4, 9, 32, 2, 4).sum((-3, -1)),
        "retrieval": np.asarray(
            extra[-1, 0] >= 32
            and extra[-1, 1] <= 8
            and gain[0, -1, 4] >= -4
            and restored
        ),
        "improved": np.asarray(wins[1, -1, 4]),
        "unique": np.asarray(wins[:2, -1][:, [0, 2, 3, 5, 7, 8]].all()),
    }


def report():
    return {
        "run": 9059,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9055, 9056, 9058)],
        "seed": 905905,
        "arms": data.ARMS,
        "layout": "Clustered by 16 pairs. Breakdown by phase, initial then 4 widths, displaced then intact, correct address / wrong address / ignored. Additional results split by language.",
    }, score(data.read(9056), data.read(9058), data.labels())


if __name__ == "__main__":
    data.io.save(data.file(9059, "score"), *report())
