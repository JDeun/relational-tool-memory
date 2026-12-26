"""R5891. Test out-of-sample retrieval and final internal improvement separately."""

import numpy as np
import rtm_identifier_metrics as metrics
import rtm_identifier_trial as trial
import rtm_prefix_signal as signal
import rtm_retrieval_plan as frozen

io = frozen.io
DEST = frozen.data.prior.file(5891, "retrieval-score")


def compare(retrieval, y):
    if (
        retrieval.shape != (2, 2, 112)
        or y.shape != (48,)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(retrieval).all()
    ):
        raise ValueError("Two readers and two signals required")
    hits = signal.align(retrieval[:, :, 64:], 2 * y.astype(float) - 1)
    diff = (hits[:, 1] - hits[:, 0]).reshape(2, 12, 4).mean(-1)
    se = diff.std(axis=1, ddof=1) / np.sqrt(12)
    count = hits.sum(-1)
    passed = (count[:, 1] - count[:, 0] >= 4) & (diff.mean(-1) - 2 * se > 0)
    return {
        "retrievalHits": hits,
        "retrievalCount": count,
        "retrievalDiff": diff,
        "retrievalSE": se,
        "retrievalPass": passed,
    }


def aggregate(v, events):
    mask = v["mask"]
    if mask.shape != (2, 2, 5, 2, 48):
        raise ValueError("Unexpected mask")
    reply = events["reply"].reshape(*mask.shape[:-1], 2, 48)
    truth = events["truth"]
    np.testing.assert_array_equal(truth[:, 1], 1 - truth[:, 0])
    np.testing.assert_array_equal(truth[0], 1 - truth[1])
    rows = []
    for i, j in np.ndindex(2, 2):
        prob = v["prob"][i]
        m = mask[i, j]
        s = metrics.metrics(prob, m, reply[i, j], truth)
        loss = (prob - truth[:, 0]) ** 2
        independent = np.where(m, loss + 0.04, 0.1875 + 0.25 * loss)
        np.testing.assert_allclose(
            s["post"], independent.mean((1, 2)), atol=1e-12, rtol=0
        )
        rows.append(
            {
                k: s[k]
                for k in ("before", "post", "tool", "delta", "se", "passes", "sign")
            }
        )
    raw = {
        k: np.stack([r[k] for r in rows]).reshape(2, 2, *rows[0][k].shape)
        for k in rows[0]
    }
    raw.update(compare(v["retrieval"], truth[0, 0]))
    raw["count"] = mask.sum(-1)
    raw["internalPass"] = raw["passes"][:, 0, 1:].all(-1)
    raw["decisions"] = np.array([raw["retrievalPass"].all(), raw["internalPass"].all()])
    raw["calibratedHits"] = signal.align(
        v["prob"][:, :, 0] - 0.5, 2 * truth[0, 0].astype(float) - 1
    )
    raw["semanticHits"] = signal.align(
        v["score"][:, :, 64:], 2 * truth[0, 0].astype(float) - 1
    )
    return raw


def report():
    lock = frozen.locks.PINS[5890]
    v = io.load(frozen.DEST, lock)
    np.testing.assert_array_equal(
        v["mask"][:, 1],
        np.broadcast_to(
            np.random.default_rng(586303).permutation(48) < 12, v["mask"][:, 1].shape
        ),
    )
    for i in (0, 1):
        np.testing.assert_array_equal(
            v["mask"][i, 0], frozen.primary.inspect.plan(v["prob"][i])["mask"]
        )
    events = trial.execute(
        v["mask"].reshape(-1, 2, 48), source=frozen.data, digest=frozen.OBS
    )
    raw = aggregate(v, events)
    return {
        "registration": frozen.data.REG,
        "run": 5891,
        "plan": lock,
        "observations": frozen.OBS,
        "models": frozen.primary.MODELS,
        "arms": frozen.ARMS,
        "rules": frozen.primary.RULES,
        "decisions": raw["decisions"].tolist(),
        "axes": "decisions are retrieval and internal benefit. post, delta, se: model,inspection,method. count adds mapping orientation. semanticHits compares raw score signs, calibratedHits compares probabilities to 0.5 with 0.5 credit for ties.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
