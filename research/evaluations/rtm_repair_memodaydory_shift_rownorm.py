"""Use the original row reduction order, retaining the scalar-first pairing."""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_shift_stream_study as test

REG = "b214e57691a5f979d2993146c5d8234d1839c334"
SEEDS = tuple(range(988301, 988309))
METHOD = partial(test.streaming, row_norm=True)


def metadata():
    return {
        **test.metadata(),
        "registration": REG,
        "seeds": list(SEEDS),
        "methods": ["dense", "rowNorm"],
    }


def collect(folder):
    peak = test.allocations(test.fixture(SEEDS[0], test.KINDS[0]), METHOD)
    io.save(
        folder / "stream.json",
        metadata(),
        {**test.generate(SEEDS, METHOD), "peak": peak},
    )


def score(folder, seal):
    path = folder / "stream.json"
    data = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **metadata(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Synthetic manifest mismatch")
    for k, fresh in test.generate(SEEDS, METHOD).items():
        if (
            data[k].tobytes() != fresh.tobytes()
            or fresh.shape != data[k].shape
            or not np.isfinite(fresh).all()
        ):
            raise ArithmeticError("Failed replay " + k)
    result = test.analyze(data)
    peak = data["peak"]
    result["candidate"] = bool(result["equivalent"] and np.all(peak[:, 0] > peak[:, 1]))
    print(json.dumps({**result, "rawSeal": seal}, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    mode, folder, *rest = sys.argv[1:]
    if mode == "record" and not rest:
        collect(Path(folder))
    elif mode == "score" and len(rest) == 1:
        score(Path(folder), *rest)
    else:
        raise ValueError("Expected record or score")
