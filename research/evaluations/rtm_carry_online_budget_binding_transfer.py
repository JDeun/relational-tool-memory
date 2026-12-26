"""R5275–5277. Qwen and Gemma binding interventions on fixed R5259 writes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cause_repair as original
import rtm_carry_online_budget_variance_export as export
import torch

pred = export.pred
ROOT = pred.ROOT
SEAL = ROOT / "rtm-autoresearch-5259-variance-commitment.json"
LOCK = "af5584396ce44c403bb98326b8bd7b4590d3bf65ef0851f05ff9aef80d5bdb07"
QWEN = ROOT / "rtm-autoresearch-5275-binding-transfer.npz"
INPUT = ROOT / "rtm-autoresearch-5276-binding-input.npz"
RESULT = ROOT / "rtm-autoresearch-5277-binding-gemma.npz"


def versions(i):
    assert pred.sha(SEAL) == LOCK
    path = pred.output(i)
    assert (
        pred.sha(path)
        == json.loads(SEAL.read_text())["files"]["research/results/" + path.name]
    )
    _, doc, _, x = export.load(i)
    return np.stack(original.versions(x)), doc["scores"][:2, :, :2]


def combine(panels, w, locks):
    rows = np.concatenate([v.reshape(-1, 2, 8) for v in panels])
    unique, index = np.unique(rows, axis=0, return_inverse=True)
    assert 0 < len(unique) <= 36864
    offsets = np.cumsum([3 * v.shape[1] for v in panels])
    indices = [b.reshape(3, -1) for b in np.split(index.ravel(), offsets[:-1])]
    for a, b in zip(indices, panels, strict=True):
        np.testing.assert_array_equal(unique[a], b)
    return {"x": unique, "w": w, "weights": locks}, indices


def build():
    return combine([versions(i)[0] for i in range(4)], *export.weights())


def validate_qwen(i, report):
    x, ref = versions(i)
    np.testing.assert_array_equal(x, report[f"writes{i}"])
    assert str(report["archive"]) == LOCK
    np.testing.assert_array_equal(report["ordinary"], [6, 0])
    z = report[f"panel{i}"]
    assert z.shape == (3, *ref.shape) and np.isfinite(z).all()
    flags = report[f"audit{i}"]
    assert flags.shape == (2, 5, 3) and np.isfinite(flags).all() and flags.max() < 1e-8
    np.testing.assert_allclose(z[0], ref, atol=1e-8, rtol=0)
    return z


@torch.no_grad()
def panel(reader, i):
    x, ref = versions(i)
    results = np.empty((3, *ref.shape))
    audit = np.zeros((2, 5, 3))
    batch = torch.from_numpy(x)
    for j, train in enumerate(pred.MODELS[:2]):
        for k, seed in enumerate(pred.dual.train.SEEDS):
            with np.load(train.output(seed)) as f:
                weights = [torch.from_numpy(f["w_" + name]) for name in original.KINDS]
            for m, kind in enumerate(original.KINDS):
                for r, rows in enumerate(batch):
                    values = torch.cat(
                        [
                            pred.dual.read(reader, b, weights[m], kind)
                            for b in rows.split(256)
                        ]
                    )
                    results[r, j, k, m] = values.numpy()
            # Full-forward probes are balanced over all three orderings.
            indices = torch.linspace(0, batch.shape[1] - 1, 4).long()
            probe = batch[:, indices].reshape(-1, 2, 8)
            z = pred.model.write(probe, weights[0])
            corners = pred.model.net.corners(z)
            raw = reader.full(corners)
            ref_full = pred.model.net.joint(raw) / reader.scale[False]
            current = pred.dual.read(reader, probe, weights[0], "internal")
            off = pred.dual.read(reader, probe, weights[0], "relationOff")
            audit[j, k] = [
                (raw - reader.logits(corners)).abs().max().item(),
                (ref_full[:, pred.dual.SLOTS] - current).abs().max().item(),
                off.abs().max().item(),
            ]
            assert audit[j, k].max() < 1e-8
            np.testing.assert_allclose(results[0, j, k], ref[j, k], atol=1e-8, rtol=0)
            print(i, j, k, flush=True)
    return {f"writes{i}": x, f"panel{i}": results, f"audit{i}": audit}


def qwen(path):
    reader = pred.model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    doc = {"archive": np.array(LOCK)}
    for i in range(4):
        doc.update(panel(reader, i))
    assert torch.equal(before, reader.base.net.ordinary())
    doc["ordinary"] = np.array([6, 0])
    for i in range(4):
        validate_qwen(i, doc)
    pred.model.save(QWEN, doc)


def verify(path=RESULT):
    data, indices = build()
    with np.load(INPUT) as f:
        assert set(data) == set(f.files)
        for k, v in data.items():
            np.testing.assert_array_equal(v, f[k])
    port = export.port
    with (
        patch.dict(port.port.FILES, {export.MODEL: "5277-binding-gemma"}),
        patch.object(port, "INPUT", pred.sha(INPUT)),
    ):
        assert path.name == RESULT.name
        scores, meta = port.read(export.MODEL, data, path.parent)
    ref, _ = export.verify()
    result = []
    for ix, expected in zip(indices, ref, strict=True):
        candidate = np.stack([scores[:, :, j] for j in ix])
        np.testing.assert_allclose(candidate[0], expected, atol=1e-8, rtol=0)
        assert not candidate[:, :, 1].any()
        result.append(candidate[:, :, 0])
    return result, meta


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4 if args.model else 1)
    if args.model:
        qwen(args.model)
    elif args.export:
        doc, _ = build()
        pred.model.save(INPUT, doc)
        print("rows", len(doc["x"]))
    else:
        print(verify(args.verify)[1])
