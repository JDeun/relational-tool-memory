"""R1112–14. Separate downstream mixture changes from retraining the internal write."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_timing_inputs as source
import torch

b, digest = source.b, source.digest
evaluate = source.timing.study.evaluate
replay = evaluate.replay
orientation = replay.orientation
canonical = orientation.direct.canonical
engine = orientation.engine
TRAIN = engine.train.TIMED
root = replay.root
archive = replay.archive


def read():
    data = b.fresh.read(source.PATH)
    assert engine.train.validate_inputs(data) == (1114, TRAIN)
    assert data["timing"] == source.TIMING and data["source"] == replay.aligned.INPUT
    x = mass(data)
    control = b.fresh.read(source.timing.PATH)
    assert digest(control) == source.TIMING
    np.testing.assert_allclose(
        x[..., 1].sum(-1).reshape(replay.shape),
        control["predictions"]["prior_timing"],
        atol=1e-10,
        rtol=0,
    )
    return data, x


def mass(data):
    return torch.tensor(
        [r["x"] for r in data["sets"][4:]], dtype=torch.float64
    ).reshape(-1, 3, 2)


def add_modes(outputs, key, x, s, u):
    assert not s[::64].any()
    for mode in ("both", "cause", "outcome"):
        p = orientation.oriented(x, s, u, mode)
        rev = orientation.oriented(x.flip(-1), s, -u, mode)
        zero = orientation.oriented(x, torch.zeros_like(s), u, mode)
        np.testing.assert_allclose(
            zero, x[..., 1].sum(-1).reshape(replay.shape), rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(p + rev, 1, rtol=0, atol=1e-10)
        assert 0 <= p.min() <= p.max() <= 1 and key + "_" + mode not in outputs
        outputs[key + "_" + mode] = p.tolist()


def internal(folder, reader, x, run):
    assert run in (993, 1114)
    prev, now = canonical.update.fit.inputs(reader["sets"][4:], "cpu")
    sign = canonical.update.direction(prev, now)
    outputs, proofs = {}, {}
    for m in replay.models:
        if run == 993:
            path = root / f"rtm-autoresearch-993-{m}.json.gz"
            summary = json.loads((root / f"rtm-autoresearch-993-{m}.json").read_bytes())
            assert b.decoder.sha256_file(path) == summary["sha256"]
        else:
            path = folder / f"r1114-{m}.json.gz"
        raw = b.fresh.read(path)
        ref = b.fresh.read(root / f"rtm-autoresearch-903-{m}.json.gz")["report"]
        scores, valid, ordinary = engine.validate(raw, m, ref, run=run)
        assert raw["orientation"] == sign.tolist()
        s = torch.from_numpy(scores).reshape(-1, 3)
        add_modes(outputs, m, x, s, sign)
        proofs[m] = {
            "sha256": b.decoder.sha256_file(path),
            "valid": valid,
            "ordinary": ordinary,
            **{
                k: raw[k]
                for k in ("checks", "readSeconds", "trainSeconds", "peakBytes")
            },
        }
    return outputs, proofs


def direct(reader, x, doc):
    prev, now = canonical.update.fit.inputs(reader["sets"][4:], "cpu")
    orig = mass(reader)
    outputs = {}
    for name, fn, mode in zip(
        canonical.NAMES,
        (
            canonical.base.bilinear,
            canonical.base.linear,
            canonical.base.bilinear,
            canonical.base.bilinear,
        ),
        ("both", "both", "cause", "outcome"),
        strict=True,
    ):
        w = torch.tensor(doc["training"][name]["matrix"], dtype=torch.float32)
        s, u = canonical.update.read(fn, prev, now, w)
        np.testing.assert_allclose(
            orientation.oriented(orig, s, u, mode),
            doc["predictions"][name],
            atol=1e-12,
            rtol=0,
        )
        if mode == "both":
            add_modes(outputs, name, x, s, u)
        else:
            outputs[name] = orientation.oriented(x, s, u, mode).tolist()
    return outputs


def prepare(run, folder=None):
    assert run in (1112, 1113, 1114)
    data, x = read()
    result = {"run": run, "inputs": TRAIN}
    if run == 1112:
        old = b.fresh.read(replay.aligned.controls.bundle)
        assert digest(old) == replay.aligned.INPUT
        doc = b.fresh.read(canonical.PATH)
        assert digest(doc) == orientation.direct.DIGEST
        predictions, meta = internal(None, old, x, 993)
        result.update(proofs=meta, reader=doc["inputs"], direct=digest(doc))
        predictions.update(direct(old, x, doc))
    elif run == 1113:
        doc = canonical.predictions(data, timing_key=TRAIN)
        result.update(
            training=doc["training"],
            reader=TRAIN,
            ties=doc["ties"],
            flipped=doc["flipped"],
        )
        predictions = direct(data, x, doc)
    else:
        predictions, meta = internal(folder, data, x, 1114)
        result.update(proofs=meta, reader=TRAIN)
    result["predictions"] = predictions
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, choices=(1112, 1113, 1114), required=True)
    parser.add_argument("--proofs", type=Path)
    args = parser.parse_args()
    assert (args.run == 1114) == bool(args.proofs)
    path = archive(args.run)
    assert not path.exists()
    doc = prepare(args.run, args.proofs)
    b.fresh.write(path, doc)
    print(digest(doc), len(doc["predictions"]))
