"""R5480. Reproduce the historical R5264 paths, separating labels from inputs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

REG = "7e3a807176d9942700d5767ee9f13cc908a4d506"
PREV = "144cd0e192554cdf8c4b760bd9715d261af6c028868562aac22878983356eb8c"
ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "rtm-autoresearch-5480-confirmation-paths.json"


def digest(arrays):
    h = sha256()
    for name, a in sorted(arrays.items()):
        if a.dtype.hasobject or not np.isfinite(a).all():
            raise ValueError(name)
        h.update(json.dumps([name, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read(root, manifest, name):
    with np.load(root / name, allow_pickle=False) as z:
        arrays = dict(z)
    if digest(arrays) != manifest[name]:
        raise ValueError("Modified paths")
    return arrays


def write(dest, doc):
    body = json.dumps(doc, sort_keys=True, allow_nan=False) + "\n"
    if not dest.exists():
        with dest.open("x") as fp:
            fp.write(body)
    if dest.read_text() != body:
        raise ValueError("Archive drift")
    print(sha256(body.encode()).hexdigest(), flush=True)


def run(root):
    import rtm_carry_online_budget_confirmation_duration_trust as prev
    import torch

    old = prev.old
    m = old.m
    torch.set_num_threads(1)
    assert m.f.pred.sha(prev.DEST) == PREV and m.f.pred.sha(old.DEST) == prev.LOCK
    root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    sizes = []

    def save(name, data):
        manifest[name] = digest(data)
        if not (root / name).exists():
            np.savez_compressed(root / name, **data)
        read(root, manifest, name)

    class Archive(old.Capture):
        def accumulate(self, pred, first, mass, weights, index):
            i, t, j, s = map(int, np.unravel_index(self.seen, (4, 2, 2, 5)))
            h, b, k = index
            wt = (weights[0] + weights[1])[h, b]
            assert (wt >= 0).all()
            keep = wt > 0
            if j == s == 0:
                if t == 0:
                    y, masks = self.labels[i]
                    save(
                        f"labels{i}.npz",
                        {
                            "y": y,
                            "windows": np.stack([masks[n] for n in old.score.WINDOWS]),
                        },
                    )
                path = m.evidence.source.path(5336 + i)
                assert m.f.pred.sha(path) == m.evidence.request.LOGS[i]
                with np.load(path) as z:
                    log = z["logRatio"][1, t, h, b, k]
                self.data = {
                    "first": first[keep],
                    "lag": (k - self.docs[i]["steps"][h, 5] - 2)[keep],
                    "index": np.stack(index)[:, keep],
                    "weight": wt[keep],
                    "log": log[keep],
                }
                self.pred = []
                self.mass = []
            np.testing.assert_array_equal(self.data["index"], np.stack(index)[:, keep])
            np.testing.assert_array_equal(self.data["first"], first[keep])
            np.testing.assert_array_equal(self.data["weight"], wt[keep])
            self.pred.append(pred[:, [7, 8, 10]][:, :, keep])
            if j == 0:
                self.mass.append(mass[:, keep])
            else:
                np.testing.assert_array_equal(self.mass[s], mass[:, keep])
            if j == 1 and s == 4:
                n = int(keep.sum())
                sizes.append(n)
                save(
                    f"paths{i}-{t}.npz",
                    dict(
                        **self.data,
                        mass=np.stack(self.mass),
                        pred=np.stack(self.pred).reshape(2, 5, 3, 3, n),
                    ),
                )
                print(i, t, n, flush=True)
            return super().accumulate(pred, first, mass, weights, index)

    report = old.report(*Archive().gather())
    assert json.loads(old.DEST.read_text()) == json.loads(json.dumps(report))
    write(
        DEST,
        {
            "run": 5480,
            "registration": REG,
            "source": "R5264 only",
            "previous": PREV,
            "reference": prev.LOCK,
            "manifest": manifest,
            "windows": old.score.WINDOWS,
            "target": old.score.TARGET,
            "arms": old.score.ARMS,
            "readouts": old.READS,
            "axes": {
                "pred": "backbone seed orientation readout path",
                "mass": "seed error path orientation",
            },
            "sizes": sizes,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
