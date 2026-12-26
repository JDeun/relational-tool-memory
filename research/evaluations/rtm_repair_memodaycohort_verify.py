"""R8972. Recount paired worlds and the progress of the learned relation reader."""

import numpy as np
import rtm_repair_memodaycohort_data as data
import rtm_repair_memodaymigration_data as old
from rtm_repair_memodaymigration_verify import _check


def _paired(hits):
    """Replay the paired bootstrap directly on per-world differences."""
    draws = np.random.default_rng(896806).integers(128, size=(4096, 128))
    difference = hits[:, :, :1] - hits
    samples = np.empty((3, 6, len(draws)), dtype=np.int64)
    for regime, arm in np.ndindex(3, 6):
        samples[regime, arm] = np.sort(difference[regime, :, arm][draws].sum(axis=1))
    limits = []
    for tail in (1, 39):
        i, rem = divmod((len(draws) - 1) * tail, 40)
        limits.append(
            ((40 - rem) * samples[..., i] + rem * samples[..., i + 1]) / (40 * 128)
        )
    return difference.sum(axis=1) / 128, np.stack(limits, axis=-1)


def verify(obs, lock, truth, score):
    source, changed = truth["source"], obs["changed"]
    pred, prob, progress = (lock[k] for k in ("pred", "prob", "progress"))
    _check(source, (3, 128, 64), "biu", 1, "source")
    _check(changed, (128, 64), "biu", 1, "changed")
    _check(pred, (3, 128, 6, 64), "biu", 1, "pred")
    _check(prob, (3, 128, 6, 64), "f", 1, "prob")
    _check(progress, (3, 128, 4, 64), "f", 1, "progress")

    expected = source[:, :, None, :]
    wrong = pred != expected
    hits = 64 - np.count_nonzero(wrong, axis=-1)
    changed_hits = np.count_nonzero(~wrong & (changed[None, :, None, :] == 1), axis=-1)
    p = prob.astype(np.float64, copy=False)
    error = np.where(expected == 0, p, 1.0 - p)
    brier = np.square(error).sum(axis=-1) / 64
    mean_brier = brier.sum(axis=1) / 128
    # At ties the reader chooses source A. The final locked decisions are
    # counted independently of the progress snapshots.
    mistakes = np.count_nonzero((progress > 0.5) != expected, axis=(1, 3))
    mean_progress = 64 - mistakes / 128
    delta, ci = _paired(hits)
    wins = (delta >= 0.5) & (ci[..., 0] > 0)
    checked = {
        "hits": hits,
        "changedHits": changed_hits,
        "brier": brier,
        "meanHits": hits.sum(axis=1) / 128,
        "meanBrier": mean_brier,
        "delta": delta,
        "ci": ci,
        "meanProgress": mean_progress,
        "poolPass": wins[:, 1] & wins[:, 2] & wins[:, 3],
        "analyticPass": wins[:, 4] & (mean_brier[:, 0] < mean_brier[:, 4]),
    }
    if checked.keys() != score.keys():
        raise ValueError("Missing or unknown R8971 score field")
    for key, value in checked.items():
        np.testing.assert_equal(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    obs = old.read(8964)
    lock, score = map(data.read, (8970, 8971))
    checked = verify(obs, lock, old.labels(obs["seeds"]), score)
    return {
        "run": 8972,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8964, 8970, 8971)],
        "layout": (
            "Shared, mixed and independent changes. Paired comparisons of the "
            "full reader against relation removal, rotation and separate training, "
            "then against the mixed analytic model with a strict Brier improvement."
        ),
    }, {
        "reproduced": np.ones(3, dtype=bool),
        "poolPass": checked["poolPass"],
        "analyticPass": checked["analyticPass"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8972, "verify"), *report())
