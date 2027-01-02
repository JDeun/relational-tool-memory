"""R1568. Apply expiring cause scores to a frozen observation ledger."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_evaluate as prior
import torch

b, replay, root = prior.b, prior.replay, prior.root
PATH = root / "rtm-autoresearch-1568-expiry.json.gz"
LOCK = "d4cfc4b980830fb087ba311fcd931dbd980c18a320afe018bd4daa1df9a0ba91"
AGES = (1, 4, 8, 64)


def expire(s, age):
    assert 1 <= age <= s.shape[-2]
    out = s.copy()
    out[..., age:, :] -= s[..., :-age, :]
    return out


def inputs():
    data, manifest, x = prior.study.inputs()
    base = b.fresh.read(prior.INTERNAL)
    direct = b.fresh.read(prior.study.PATH)
    assert prior.digest(base) == LOCK and prior.digest(direct) == prior.LOCK
    signals, hashes, expected = {}, {}, {}
    for name in replay.models:
        path = root / f"rtm-autoresearch-1105-{name}.json.gz"
        hashes[name] = b.decoder.sha256_file(path)
        assert hashes[name] == base["proofs"][name]["sha256"]
        meta = b.fresh.read(root / f"rtm-autoresearch-903-{name}.json.gz")["report"]
        s, valid, preserved = replay.engine.validate(
            b.fresh.read(path), name, meta, run=1105
        )
        assert valid and preserved
        signals[name] = s
        expected[name] = base["predictions"]["sequence_" + name + "_carry"]
    fit = prior.study.fit.base
    prev, now = fit.inputs(data["sets"][4:], "cpu")
    for name in ("linear", "bilinear"):
        key = "span_" + name
        w = torch.tensor(direct["training"][key]["matrix"], dtype=torch.float32)
        _, logits = fit.predict(
            getattr(replay.direct.full.score.base, name), prev, now, w
        )
        signals[name] = logits.numpy().reshape(*replay.shape, 3).astype(float)
        expected[name] = direct["predictions"][key + "_carry"]
    return data, manifest, x, signals, expected, hashes


def streams(signals):
    out = {}
    for name, s in signals.items():
        assert not s[:, :, 0].any()
        for age in AGES:
            value = expire(s, age)
            out[f"{name}_{age}"] = value
            undo = s.copy()
            undo[:, :, 31] = 0
            v = expire(undo, age)
            np.testing.assert_array_equal(v[:, :, :31], value[:, :, :31])
            delta = np.zeros_like(value)
            delta[:, :, 31] = -s[:, :, 31]
            if 31 + age < 64:
                delta[:, :, 31 + age] = s[:, :, 31]
            np.testing.assert_allclose(v - value, delta, rtol=0, atol=1e-12)
            if age == 4:
                out[name + "_undo"] = v
                undo[:, :, 31] = s[:, :, 31]
                out[name + "_restored"] = expire(undo, age)
    return out


def run(folder):
    data, manifest, x, s, expected, hashes = inputs()
    start = perf_counter()
    seq = streams(s)
    seq["removed"] = np.zeros_like(next(iter(s.values())))
    scores = np.stack(list(seq.values())).reshape(len(seq), 12, 32, 64, 3)
    post = []
    for i, item in enumerate(data["sets"][4:]):
        v = item["version"]
        factors = replay.state.factors.load(folder, v)
        assert (
            replay.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        final = replay.state.replay(factors, scores[:, i])[2]
        post.append(final[..., 1].sum(-1))
        print(v, flush=True)
    values = dict(
        zip(seq, np.stack(post, axis=1).reshape(len(seq), *replay.shape), strict=True)
    )
    np.testing.assert_allclose(
        values.pop("removed"), x[..., 1].sum(-1), atol=1e-10, rtol=0
    )
    checks = {}
    for name in s:
        ref = values[name + "_4"]
        undo = values.pop(name + "_undo")
        restored = values.pop(name + "_restored")
        np.testing.assert_array_equal(ref[:, :, :31], undo[:, :, :31])
        np.testing.assert_array_equal(ref, restored)
        full = values.pop(name + "_64")
        np.testing.assert_allclose(full, expected[name], rtol=0, atol=1e-12)
        checks[name] = {
            "fullError": float(abs(full - expected[name]).max()),
            "restoreError": float(abs(ref - restored).max()),
            "afterExpiryChanged": int(
                (abs(ref[:, :, 35:] - undo[:, :, 35:]) > 1e-12).sum()
            ),
        }
    print("replaySeconds", perf_counter() - start, flush=True)
    assert len(values) == 15 and all(
        a.min() >= 0 and a.max() <= 1 for a in values.values()
    )
    return {
        "run": 1568,
        "parent": LOCK,
        "proofs": hashes,
        "checks": checks,
        "predictions": {k: v.tolist() for k, v in values.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = run(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(prior.digest(doc), doc["checks"])
