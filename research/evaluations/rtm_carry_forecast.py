"""R1101/02. Persist internal or direct cause evidence with the same observation history."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_state as state
import rtm_orientation_internal as orientation
import torch

b, root = state.b, state.root
aligned = state.aligned
engine = orientation.engine
direct = aligned.direct
digest = aligned.trial.digest
models = engine.full.score.MODELS
shape = (3, 128, 64)


def archive(n):
    return root / f"rtm-autoresearch-{n}-forecasts.json.gz"


def scores(data, canonical):
    width = 993 if canonical else 983
    fit = orientation.update.fit
    prev, now = fit.inputs(data["sets"][4:], "cpu")
    _, _, sign = orientation.update.orient(prev, now)
    raw = b.fresh.read(
        orientation.direct.canonical.PATH if canonical else aligned.controls.path
    )
    assert digest(raw) == (orientation.direct.DIGEST if canonical else aligned.PRED)
    x = np.asarray([r["x"] for r in data["sets"][4:]]).reshape(*shape, 3, 2)
    all_s, refs = {}, {}

    def centered(s):
        e, _ = orientation.update.axes(s, sign)
        return e.numpy().reshape(*shape, 3)

    for name, fn in (
        ("linear", direct.full.score.base.linear),
        ("bilinear", direct.full.score.base.bilinear),
    ):
        key = "canonical" + name.title() if canonical else name
        w = torch.tensor(raw["training"][key]["matrix"], dtype=torch.float32)
        if canonical:
            raw_s, u = orientation.update.read(fn, prev, now, w)
            assert torch.equal(sign, u)
            y = orientation.oriented(torch.from_numpy(x).reshape(-1, 3, 2), raw_s, u)
            np.testing.assert_allclose(y, raw["predictions"][key], rtol=0, atol=1e-12)
            v = centered(raw_s)
        else:
            _, s = fit.predict(fn, prev, now, w)
            v = s.numpy().reshape(*shape, 3)
            np.testing.assert_allclose(
                direct.forecast(x, v),
                raw["predictions"]["aligned" + name.title()],
                rtol=0,
                atol=1e-12,
            )
        all_s[name] = v
    if canonical:
        key = "canonicalCause"
        w = torch.tensor(raw["training"][key]["matrix"], dtype=torch.float32)
        raw_s, _ = orientation.update.read(
            direct.full.score.base.bilinear, prev, now, w
        )
        v = centered(raw_s)
        np.testing.assert_allclose(
            direct.forecast(x, v), raw["predictions"][key], rtol=0, atol=1e-12
        )
        all_s["trainedCause"] = v
    for m in models:
        path = root / f"rtm-autoresearch-{width}-{m}.json.gz"
        meta = json.loads((root / f"rtm-autoresearch-{width}-{m}.json").read_bytes())
        proof = b.fresh.read(path)
        assert b.decoder.sha256_file(path) == meta["sha256"]
        report = b.fresh.read(root / f"rtm-autoresearch-903-{m}.json.gz")["report"]
        s, valid, preserved = engine.validate(proof, m, report, run=width)
        assert valid and preserved and meta["valid"] and meta["ordinary"]
        refs[m] = meta["sha256"]
        if canonical:
            assert proof["orientation"] == sign.tolist()
            s = centered(torch.from_numpy(s).reshape(-1, 3))
        all_s[m] = s
    assert all(not s[:, :, 0].any() for s in all_s.values())
    return all_s, refs, x


def prepare(folder, canonical):
    data = b.fresh.read(aligned.controls.bundle)
    assert digest(data) == aligned.INPUT
    manifest = json.loads(state.PATH.read_bytes())
    assert manifest["inputs"] == aligned.INPUT
    signals, refs, x = scores(data, canonical)
    outputs, checks = replay(folder, data, manifest, signals, x, models)
    return {
        "run": 1102 if canonical else 1101,
        "source": aligned.INPUT,
        "proofs": refs,
        "factors": digest(manifest),
        "afterRevocation": checks,
        "predictions": {n: v.tolist() for n, v in outputs.items()},
    }


def replay(folder, data, manifest, signals, x, verify):
    outputs = {}
    streams = {"off": np.zeros((*shape, 3))}
    for key, s in signals.items():
        outputs[key + "_current"] = direct.forecast(x, s)
        streams[key + "_carry"] = s
        streams[key + "_half"] = s / 2
        streams[key + "_negative"] = -s
    # Revoke one update and restore it for every environment.
    for m in verify:
        original = streams[m + "_carry"]
        withdrawn = original.copy()
        withdrawn[:, :, 31] = 0
        restored = withdrawn.copy()
        restored[:, :, 31] = original[:, :, 31]
        streams[m + "_withdrawn"] = withdrawn
        streams[m + "_restored"] = restored
    block = np.stack(list(streams.values())).reshape(len(streams), 12, 32, 64, 3)
    local, post = [], []
    for j, row in enumerate(data["sets"][4:]):
        v = row["version"]
        factors = state.factors.load(folder, v)
        assert state.factors.digest(factors) == manifest["versions"][str(v)]["factors"]
        _, intermediate, final = state.replay(factors, block[:, j])
        np.testing.assert_allclose(final[0], row["x"], rtol=0, atol=1e-10)
        local.append(intermediate[..., 1].sum(-1))
        post.append(final[..., 1].sum(-1))
        print(v, file=sys.stderr, flush=True)
    l, p = (
        np.stack(rows, axis=1).reshape(len(streams), *shape) for rows in (local, post)
    )
    for i, name in enumerate(streams):
        outputs[name] = p[i]
        if name.endswith("_carry"):
            outputs[name.removesuffix("_carry") + "_history"] = l[i]
    checks = {}
    for m in verify:
        current = outputs[m + "_carry"]
        undo = outputs.pop(m + "_withdrawn")
        restored = outputs.pop(m + "_restored")
        np.testing.assert_array_equal(restored, current)
        np.testing.assert_array_equal(undo[:, :, :31], current[:, :, :31])
        np.testing.assert_allclose(
            undo[:, :, 31], outputs[m + "_history"][:, :, 31], atol=1e-12, rtol=0
        )
        checks[m] = {
            "restoreError": float(abs(restored - current).max()),
            "laterChanges": int(
                (abs(undo[:, :, 32:] - current[:, :, 32:]) > 1e-12).sum()
            ),
        }
    np.testing.assert_allclose(
        outputs.pop("off"), x[..., 1].sum(-1), rtol=0, atol=1e-10
    )
    assert all(v.min() >= 0 and v.max() <= 1 for v in outputs.values())
    return outputs, checks


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--canonical", action="store_true")
    args = parser.parse_args()
    path = archive(1102 if args.canonical else 1101)
    assert not path.exists()
    doc = prepare(args.folder, args.canonical)
    b.fresh.write(path, doc)
    print(digest(doc), doc["afterRevocation"])
