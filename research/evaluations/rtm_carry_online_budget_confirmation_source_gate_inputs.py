"""Export feature-only CI gate inputs after a raw-duration attribution swap."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_train as train
import rtm_carry_online_budget_confirmation_source_service_replay as replay

FIELDS = ("x", "wrong", "restored")


def _transform(raw, location, spread, x):
    if (
        raw.ndim != 2
        or not len(raw)
        or raw.shape[1] != 16
        or x.shape != (len(raw), 2, 8)
        or location.shape != (12,)
        or spread.shape != (12,)
        or not (spread > 0).all()
        or any(
            a.dtype != np.float64 or not np.isfinite(a).all()
            for a in (raw, location, spread, x)
        )
    ):
        raise ValueError("Invalid CI feature matrix or scaling parameters")
    np.testing.assert_array_equal(train.scale(raw, location, spread), x)
    swapped = raw.copy()
    swapped[:, [0, 3]] = swapped[:, [3, 0]]
    wrong = train.scale(swapped, location, spread)
    unchanged = np.ones((2, 8), dtype=bool)
    unchanged[0, [0, 3]] = False
    np.testing.assert_array_equal(wrong[:, unchanged], x[:, unchanged])
    swapped[:, [0, 3]] = swapped[:, [3, 0]]
    np.testing.assert_array_equal(swapped, raw)
    restored = train.scale(swapped, location, spread)
    np.testing.assert_array_equal(restored, x)
    return {"x": x, "wrong": wrong, "restored": restored}


def _flow(sources, size):
    # Verify the original locks and chronology with the same loader as R5738.
    verified = replay.load_flow(sources)
    if len(verified["ids"]) != size:
        raise ValueError("Unexpected CI flow size")
    if (np.diff(verified["start"]) <= 0).any():
        raise ValueError("The lag control requires strictly increasing start times")
    offset = 0
    scales = None
    chunks = []
    for run, label, _ in sources:
        path = replay.score.path(run, label).with_suffix(".npz")
        with np.load(path, allow_pickle=False) as f:
            x = f["x"]
            rows = slice(offset, offset + len(x))
            for key in ("ids", "start", "head"):
                np.testing.assert_array_equal(f[key], verified[key][rows])
            location, spread = f["location"], f["spread"]
            if scales is not None:
                np.testing.assert_array_equal(location, scales[0])
                np.testing.assert_array_equal(spread, scales[1])
            scales = location, spread
            chunks.append(_transform(f["observations"], location, spread, x))
            offset += len(x)
    if offset != size:
        raise ValueError("Incomplete CI flow")
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in FIELDS}


def pack():
    """Concatenate the research flow then the independently scaled service flow."""
    research = _flow(replay.SOURCES[:2], 730)
    service = _flow(replay.SOURCES[2:], 739)
    return {key: np.concatenate((research[key], service[key])) for key in FIELDS}


def emit(dest):
    """Create an exclusive NPZ or verify a previous copy without overwriting it."""
    dest = Path(dest)
    if dest.suffix != ".npz":
        raise ValueError("Expected an NPZ destination")
    data = pack()
    if not dest.exists():
        with dest.open("xb") as stream:
            np.savez_compressed(stream, **data)
    with np.load(dest, allow_pickle=False) as saved:
        if sorted(saved.files) != sorted(FIELDS):
            raise ValueError("Only the three feature arrays may be exported")
        for key in FIELDS:
            np.testing.assert_array_equal(saved[key], data[key], strict=True)
    print(hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    emit(parser.parse_args().destination)
