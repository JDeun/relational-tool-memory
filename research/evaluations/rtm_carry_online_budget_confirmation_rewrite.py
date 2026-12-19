"""R5487. Form synchronized write tables from R5259 without any target labels."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from research.runtime.rtm_reversible_cause_write import ReversibleCauseWrite

REG = "c8d3601d00e230ff2fd6201965d6ba7f0f451493"
ROOT = Path(__file__).resolve().parents[1] / "results"
ARCHIVE = ROOT / "rtm-autoresearch-5259-variance-commitment.json"
SEAL = "af5584396ce44c403bb98326b8bd7b4590d3bf65ef0851f05ff9aef80d5bdb07"
REFERENCE = ROOT / "rtm-autoresearch-5275-binding-transfer.npz"
LOCK = "99db824d1e010272c09e22788be365002be863f96783aee610c05999d6403396"
DEST = ROOT / "rtm-autoresearch-5487-confirmation-rewrite.npz"
MODES = ("original", "adaptive", "full", "half", "reverse")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    path = ROOT / ("rtm-autoresearch-" + name + ".npz")
    assert sha(ARCHIVE) == SEAL
    assert (
        sha(path)
        == json.loads(ARCHIVE.read_text())["files"]["research/results/" + path.name]
    )
    return np.load(path)


def indices(doc):
    before = doc["initial_index"].reshape(2, 256, 9)
    after = before.copy()
    after[:, doc["use"]] = doc["refresh_index"].reshape(2, -1, 9)
    return np.stack([before, after])


def build(r, first, verified):
    module = ReversibleCauseWrite()
    original = torch.from_numpy(r)
    a, b = map(torch.from_numpy, (first, verified))
    changed, gate = module(original, a, b)
    restored, _ = module(original, a, a)
    assert torch.equal(restored, original)
    for k in (-1, 1):
        z, g = module(*(t.roll(k, -1) for t in (original, a, b)))
        assert torch.equal(z, changed.roll(k, -1)) and torch.equal(g, gate)
    return np.stack(
        [
            r,
            changed.numpy(),
            verified,
            0.5 * (r + verified),
            torch.lerp(original, b, 1 - gate).numpy(),
        ]
    ), gate.numpy()[..., 0]


def panel(i, archive):
    with (
        read(f"{5233 + i}-replication-inputs") as inp,
        read(f"{5241 + i}-variance-scores") as doc,
        read(f"{5247 + i}-variance-value") as value,
    ):
        steps = inp["steps"]
        idx = indices(doc)
        active = doc["use"]
        np.testing.assert_array_equal(active, steps[:, 6] > steps[:, 5] + 2)
        writes = archive[f"writes{i}"][0]
        np.testing.assert_array_equal(writes[:, 0], doc["x"][:, :8])
        original = writes[idx]
        np.testing.assert_array_equal(original[0, ..., 0, :], original[1, ..., 0, :])
        r = original[..., 0, 4:7]
        a, b = value["state"].transpose(0, 3, 1, 2, 4, 5)
        assert value["audit"].max() < 1e-10
        cols, gate = build(r, a, b)
        first, g = build(r[0], a[0], b[0])
        np.testing.assert_array_equal(first, cols[:, 0])
        np.testing.assert_array_equal(g, gate[0])
        np.testing.assert_array_equal(cols[:, 0, :, ~active], cols[:, 1, :, ~active])
        combined = np.broadcast_to(original, (len(MODES), *original.shape)).copy()
        combined[..., 0, 4:7] = cols
        rows = combined.reshape(len(MODES), -1, 16).transpose(1, 0, 2)
        unique, inv = np.unique(
            rows.reshape(len(rows), -1), axis=0, return_inverse=True
        )
        table = unique.reshape(-1, len(MODES), 2, 8).transpose(1, 0, 2, 3).copy()
        inv = inv.reshape(idx.shape)
        np.testing.assert_array_equal(table[:, inv], combined)
        np.testing.assert_array_equal(table[0, inv], original)
        assert np.isfinite(table).all()
        print(
            i,
            len(unique),
            active.sum(),
            gate[0].mean(),
            gate[1, :, active].mean(),
            flush=True,
        )
        return {
            "table": table,
            "index": inv,
            "original": idx,
            "gate": gate,
            "steps": steps,
            "verified": b,
            "first": a,
        }


def run():
    assert sha(REFERENCE) == LOCK
    arrays = {
        "registration": np.array(REG),
        "modes": np.asarray(MODES),
        "archive": np.array(SEAL),
        "reference": np.array(LOCK),
    }
    with np.load(REFERENCE) as source:
        for i in range(4):
            arrays.update({name + str(i): x for name, x in panel(i, source).items()})
    if not DEST.exists():
        with DEST.open("xb") as fp:
            np.savez_compressed(fp, **arrays)
    with np.load(DEST) as z:
        assert set(z.files) == set(arrays)
        for name, a in arrays.items():
            np.testing.assert_array_equal(z[name], a)
    print(sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    run()
