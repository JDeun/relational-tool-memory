"""Losslessly reconstruct predictions from the signed R803 traces and the R805 simulated inputs."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_notice_partition as trial

ROOT = trial.ROOT
NAME = "rtm-autoresearch-805"
ARCHIVE = ROOT / f"{NAME}-replay.npz"


def fingerprint(array):
    return sha256(np.rint(array * 1e9).astype("<i8").tobytes()).hexdigest()


def encode(folder):
    order, swap, u, relative, rates = trial.run.assignments()
    indices = np.argsort(np.random.default_rng(80501).random((512, 8, 4)), axis=-1)
    rates["shuffled"] = np.where(np.vstack([indices, indices]) < 2, 0.85, 0.15)
    fields = {"order": order, "swap": swap, "relative": relative, "names": list(rates)}
    for name, rate in rates.items():
        fields[f"{name}_match"] = (u < rate) ^ swap
        with np.load(folder / f"{NAME}-{name}.npz", allow_pickle=False) as src:
            fields[f"{name}_prior"] = src["lastPrior"]
            for key in (*trial.PARTITIONS, "learned"):
                fields[f"{name}_{key}"] = fingerprint(src[key])
    np.savez_compressed(ARCHIVE, **fields)


def decode(folder=None, verify=None):
    arc = trial.b.fresh.read(ROOT / "rtm-autoresearch-803-notice-evidence.json.gz")
    assert trial.run.digest(arc["sealed"]) == arc["seal"]
    traces = np.asarray(arc["sealed"]["data"]["traces"])
    with np.load(ARCHIVE, allow_pickle=False) as src:
        panel = traces[src["order"], src["swap"].astype(int)]
        a, c, _, r = np.moveaxis(panel[..., :8, :], -1, 0)
        last = panel[..., -1, 3]
        for name in src["names"]:
            match = src[f"{name}_match"]
            parts, starts = trial.model(np.where(match[..., None], r, 1 - r), np.where(match, last, 1 - last))
            out = {"lastPrior": src[f"{name}_prior"]}
            np.testing.assert_allclose(out["lastPrior"], starts[:, -1], rtol=0, atol=1e-12)
            for key, h in parts.items():
                value = c + trial.run.study.method.trial.cue.update(r, np.where(match[..., None], h, 1 - h)) * (a - c)
                assert fingerprint(value) == str(src[f"{name}_{key}"])
                out[key] = value
            filename = f"{NAME}-{name}.npz"
            if verify:
                with np.load(verify / filename, allow_pickle=False) as orig:
                    for key, value in out.items():
                        np.testing.assert_array_equal(value, orig[key])
            if folder:
                folder.mkdir(exist_ok=True, parents=True)
                np.savez_compressed(folder / filename, **out)
            print(name, len(parts), "prediction arrays verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encode", type=Path)
    p.add_argument("--restore", type=Path)
    args = p.parse_args()
    if args.encode:
        encode(args.encode)
    decode(args.restore, args.encode)
