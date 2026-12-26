"""Join the two locked CI flows to their original frozen reader features."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_replay as replay

score = replay.score


def _training():
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    score.source.prev.verify(score.fit.DEST, score.FITTED)
    if score.check.sha(score.train.RAW) != score.live.LOCK:
        raise ValueError("Unexpected R5728 training digest")
    with np.load(score.train.RAW, allow_pickle=False) as tr:
        y = tr["y"]
        if int(tr["run"]) != 5728 or not np.isin(y, (0, 1, 2)).all():
            raise ValueError("Invalid R5728 training labels")
        prior = (np.bincount(y, minlength=3) + 1) / (len(y) + 3)
    with np.load(score.fit.RAW, allow_pickle=False) as fitted:
        order = fitted["order"]
    return prior, order


def _part(source, flow, offset, order):
    run, label, lock = source
    path = score.path(run, label)
    score.source.prev.verify(path, lock)
    meta = json.loads(path.read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        x = f["x"]
        if (
            x.shape != (len(x), 2, 8)
            or x.dtype != np.float64
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid archived CI inputs")
        rows = slice(offset, offset + len(x))
        for key in ("ids", "start", "head"):
            np.testing.assert_array_equal(f[key], flow[key][rows])
        digest = hashlib.sha256(score.pack(x)).hexdigest()
        for key, expected in {
            "run": run,
            "training": score.fit.LOCK,
            "trained": score.TRAINED,
            "fitted": score.FITTED,
            "inputs": digest,
            "predictions": meta["predictions"],
        }.items():
            np.testing.assert_array_equal(meta[key], expected)
            np.testing.assert_array_equal(f[key], expected)
        # Service inputs were standardized using R5734, not the R5728 scale.
        # Keep R5735's original filtered rows and R5728's prior and weights.
        if run == 5735:
            transfer = replay.mask.transfer
            score.source.prev.verify(transfer.cal.DEST, transfer.LOCK)
            np.testing.assert_array_equal(meta["calibration"], transfer.LOCK)
            np.testing.assert_array_equal(f["calibration"], transfer.LOCK)
            scale_path = transfer.cal.DEST.with_suffix(".npz")
        else:
            scale_path = score.train.RAW
        with np.load(scale_path, allow_pickle=False) as scale:
            for key in ("location", "spread", "limits"):
                np.testing.assert_array_equal(f[key], scale[key])
            rebuilt = score.train.scale(
                f["observations"], scale["location"], scale["spread"]
            )
            np.testing.assert_array_equal(rebuilt, x)

    features = []
    for b, (name, expected) in enumerate(
        zip(score.BONES, meta["predictions"], strict=True)
    ):
        inference = score.path(run, "infer-" + name)
        score.source.prev.verify(inference, expected)
        prob, actual = score.validate_reader(run, b, digest, x, order)
        if actual != expected:
            raise ValueError("Changed reader prediction digest")
        np.testing.assert_allclose(
            prob, flow["probs"][rows, b, :, :9], rtol=0, atol=1e-14
        )
        with np.load(inference.with_suffix(".npz"), allow_pickle=False) as reader:
            h = reader["features"]
            if (
                h.shape != (len(x), 3, 9, 16)
                or h.dtype != np.float64
                or not np.isfinite(h).all()
            ):
                raise ValueError("Invalid archived reader features")
            features.append(h)
    return x.reshape(len(x), 16), np.stack(features, axis=1)


def load(name):
    """Load a chronological flow with flat inputs, aligned projections and prior."""
    if name not in replay.FLOWS:
        raise ValueError("Unknown CI flow")
    sources = replay.SOURCES[:2] if name == "research" else replay.SOURCES[2:]
    prior, order = _training()
    flow = replay.load_flow(sources)
    offset = 0
    chunks = []
    for source in sources:
        x, h = _part(source, flow, offset, order)
        offset += len(x)
        chunks.append((x, h))
    if offset != len(flow["ids"]):
        raise ValueError("Incomplete flow")
    return {
        **flow,
        "prior": prior,
        "x": np.concatenate([a for a, _ in chunks]),
        "features": np.concatenate([h for _, h in chunks]),
    }
