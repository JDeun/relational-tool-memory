"""Development-only score. Always pass a remote-verified pre-score seal."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodaydory_fit import fit
from rtm_repair_memodaydory_pilot import REG, picks, prepare


def validate(folder, sha):
    info = folder / "pilot.json"
    contents = m.io.load(info, sha)
    manifest = json.loads(info.read_text())
    if (
        manifest["registration"] != REG
        or tuple(manifest["arms"]) != m.TIMED
        or manifest["backend"] != "cpu"
    ):
        raise ValueError("Wrong pilot")
    with tempfile.TemporaryDirectory() as root:
        src = Path(root) / "pilot.npz"
        prepare(src)
        if manifest["inputs"] != m.io.sha(src):
            raise ValueError("Unexpected split")
        with np.load(src) as w:
            y = w["y"]
    if m.io.sha(folder / "fit.npz") != manifest["fit"]:
        raise ValueError("Training changed")
    with np.load(folder / "fit.npz") as w:
        ref = fit(w, y)
        for tag, v in ref.items():
            if tag.endswith("W"):
                continue
            if tag.endswith("V"):
                name = tag[:-1]
                for new, old, left, right in zip(
                    ref[name + "W"], w[name + "W"], v, w[tag], strict=True
                ):
                    # Compare low-rank maps without materializing a dense weight matrix.
                    rotation = left @ right.T
                    np.testing.assert_allclose(
                        left, rotation @ right, rtol=1e-4, atol=2e-6
                    )
                    np.testing.assert_allclose(
                        new @ rotation, old, rtol=1.0e-4, atol=1.0e-5
                    )
            else:
                np.testing.assert_allclose(w[tag], v, rtol=1.0e-5, atol=1.0e-6)
    rng = np.random.default_rng(975301)
    np.testing.assert_array_equal(
        contents["order"],
        np.stack([rng.permutation(5) for _ in range(4)]).reshape(2, 2, 5),
    )
    score = contents["pred"]
    if score.shape != (2, 5, 2, 8) or not np.isfinite(score).all():
        raise ValueError("Wrong grid")
    for key in ("ns", "baseline", "peak"):
        v = contents[key]
        if v.shape != (2, 5, 2) or v.dtype.kind not in "iu" or (v <= 0).any():
            raise ValueError(key)
    if (contents["peak"] < contents["baseline"]).any():
        raise ValueError("RSS")
    return contents


def summarize(raw, target):
    score = raw["pred"].reshape(2, 5, 16)
    if target.shape != (16,) or not np.isin(target, [0, 1]).all():
        raise ValueError("Expected 16 labels")
    ok = (score > 0) == target
    hits = ok.sum(-1)
    wall = raw["ns"].sum(-1) / 1e9
    pair = target[::2] != target[1::2]
    return {
        "target": target,
        "hits": hits,
        "paired": np.stack([(ok & ~ok[:, :1]).sum(-1), (~ok & ok[:, :1]).sum(-1)], -1),
        "seconds": wall,
        "msPerItem": wall * 1000 / 16,
        "peakMiB": raw["peak"].max(-1) / 2**20,
        "incrementMiB": (raw["peak"] - raw["baseline"]).max(-1) / 2**20,
        "yes": (score > 0).sum(-1),
        "varying": ok.reshape(2, 5, 8, 2)[:, :, pair].sum((-1, -2)),
        "variedCount": np.array(2 * pair.sum()),
        "answerChanged": ((score > 0) != (score[:, 1:2] > 0)).sum(-1),
    }


def report(folder, sha):
    raw = validate(folder, sha)
    ids = picks()
    if len(set(ids)) != 32 or np.max(ids[:16]) >= 128 or np.min(ids[16:]) < 128:
        raise ValueError("Expected disjoint situations")
    target = m.read(9749)["y"][ids[16:]]
    return summarize(raw, target)


if __name__ == "__main__":
    result = report(Path(sys.argv[1]), sys.argv[2])
    print(
        json.dumps(
            {name: v.tolist() for name, v in result.items()},
            sort_keys=True,
            allow_nan=False,
        )
    )
