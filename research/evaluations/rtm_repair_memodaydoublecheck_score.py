"""R9095. Replay each corrected direction on the observed two-tenant panel."""

import numpy as np
import rtm_repair_memodaydoublecheck_data as data


def replay(past, change, decision, panel, labels):
    # For a fixed document, reversing the relation exchanges the two actual
    # tenant outputs. Reuse only those two measured branches.
    if change.shape[-1] != 64 or decision.shape != (*change.shape[:-1], 5, 64):
        raise ValueError("Invalid interventions")
    correct_action = labels[None] ^ (1 - past[:, None]) ^ np.arange(2)[:, None, None]
    columns = []
    for a in (1, 4, 0):
        normal = (panel[a] == correct_action).sum((0, -1))
        reversed_hits = (panel[a, ::-1] == correct_action).sum((0, -1))
        mismatch = decision != change[..., None, :]
        if a != 1:
            mismatch = mismatch[..., :1, :]
        columns.append(np.where(mismatch, reversed_hits, normal).sum(-1))
    hits = np.concatenate(columns, axis=-1)
    np.testing.assert_array_equal(hits[..., -1], np.full(change.shape[:-1], 256))
    return hits


def grade(errors, hits):
    diff = np.concatenate(
        (errors - errors[..., :1], hits[..., :1] - hits), axis=-1
    ).mean(2)
    if diff.shape != (256, 3, 12):
        raise ValueError("Missing environment")
    draw = np.random.default_rng(909505).integers(256, size=(4096, 256))
    mass = np.array([np.bincount(ix, minlength=256) for ix in draw])
    replicates = (mass @ diff.reshape(256, 36)).reshape(4096, 3, 12) / 256
    ci = np.moveaxis(np.quantile(replicates, [0.025, 0.975], axis=0), 0, -1)
    means = diff.mean(0)
    passed = (means[0] >= np.array([2, 2, 2, 0.5, 2] + [8] * 7)) & (ci[0, :, 0] > 0)
    return {
        "errors": errors,
        "hits": hits,
        "ci": ci,
        "effect": means,
        "useful": np.asarray(passed[[1, 2, 6, 7]].all()),
        "strong": np.asarray(passed[3]),
        "unique": np.asarray(passed[[10, 11]].all()),
    }


def report():
    obs, pol = data.read(9092), data.read(9094)
    change = obs["change"]
    pred = pol["decision"]
    errors = (change[..., None, :] != pred).sum(-1)
    hits = replay(
        obs["past"], change, pred, data.prev.read(9078)["pred"][0], data.prev.labels()
    )
    return {
        "run": 9095,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9075, 9078, 9092, 9094)],
        "arms": data.ARMS,
        "seed": 909505,
        "layout": "Errors per 64 sites and correct actions per 512 paired responses. Effects first reduce site errors, then increase model hits. Equal-weight mean of both regimes before resampling.",
    }, grade(errors, hits)


if __name__ == "__main__":
    data.io.save(data.file(9095, "score"), *report())
