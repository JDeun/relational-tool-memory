"""R1541. Replay a corrupted confirmation, withdraw it, then restore the signed answer."""

import argparse
from pathlib import Path

import numpy as np
import rtm_age_audit_write as w
import torch

seal = w.seal
f = seal.forecasts
PATH = seal.root / "rtm-autoresearch-1541-rewrite.json.gz"


def reconstruct(items, pair):
    # Keep the signed record intact. Only the consumer sees the inverted bit.
    raw = seal.b.fresh.read(seal.signed.RAW)
    signed = seal.signed.collect(saved=raw)
    h, _, _ = seal.plan.panel.source.learn()
    weights = seal.b.decoder.RevisionWeights.load(seal.b.decoder.plan.WEIGHTS)
    corrupt, steps = [], []
    for item in items:
        for (j, args), c in zip(
            seal.plan.cases(weights, item, h), item["choices"], strict=True
        ):
            i = len(steps)
            row = signed["records"][i]
            assert (row["version"], row["group"]) == (item["version"], j)
            assert c == seal.plan.choice(j, args)
            t = c["step"]
            first, prior, rows, ledger, schedule = args

            def consume(
                bit,
                rows=rows,
                t=t,
                first=first,
                prior=prior,
                ledger=ledger,
                schedule=schedule,
            ):
                observed = list(rows)
                if bit is not None:
                    observed[t] = f.study.condition(observed[t], bit, 0.001)
                return f.frozen.source.one((first, prior, observed, ledger, schedule))

            wrong = consume(1 - row["bit"])
            gone = consume(None)
            fixed = consume(row["bit"])
            np.testing.assert_array_equal(fixed, pair[1, i])
            np.testing.assert_array_equal(gone, pair[0, i])
            np.testing.assert_array_equal(wrong[:t], fixed[:t])
            corrupt.append(wrong)
            steps.append(t)
        print("reconstructed", item["version"], len(steps), flush=True)
    assert len(steps) == 128 and raw == seal.b.fresh.read(seal.signed.RAW)
    return np.stack(corrupt), np.asarray(steps)


def run(path, lock):
    assert seal.sha(w.PATH) == lock
    doc = seal.b.fresh.read(w.PATH)
    items, pair, base, _ = seal.inputs()
    wrong, t = reconstruct(items, pair)
    valid = np.asarray([e["matched"] for e in items], bool)
    pre = np.arange(64)[None, :] < t[:, None]
    damaged = w.encode(pair[0], wrong)
    fixed = w.encode(*pair)
    neutral = w.encode(pair[0], pair[0])
    for left, right in zip(damaged, fixed, strict=True):
        assert torch.equal(left[pre.ravel()], right[pre.ravel()])
    ix = torch.tensor(np.arange(128) * 64 + t)
    torch.set_num_threads(4)
    net = w.query.Query(path)
    cache = {swap: w.prepare(net, damaged[1], swap) for swap in (False, True)}
    predictions = {
        "disabled": damaged[2].reshape(128, 64).tolist(),
        "reassess": base[0].tolist(),
    }
    for k in (*w.TRAIN, *w.ABLATE):
        mat = torch.tensor(doc["weights"][k if k in w.TRAIN else "internal"]["matrix"])
        p, _ = w.predict(net, damaged, cache, mat, k)
        values = p.numpy()
        expected = np.asarray(doc["predictions"][k])[valid]
        np.testing.assert_allclose(values[pre], expected[pre], rtol=0, atol=1e-10)
        predictions[k] = p.tolist()

    mat = torch.tensor(doc["weights"]["internal"]["matrix"])
    # One mutable pair of slots per history.
    buffer = torch.zeros(128, 2, 8, dtype=torch.float64)
    checks = {}
    records = {}
    good = np.asarray(doc["predictions"]["internal"])[valid]
    gone = np.asarray(doc["hooks"]["withdrawnPrediction"]).reshape(128, 64)
    for name, inp, wanted in (
        ("corrupt", damaged, predictions["internal"]),
        ("withdraw", neutral, gone),
        ("restore", fixed, good),
    ):
        x, q, p = (v[ix] for v in inp)
        buffer.copy_(w.query.writes(x, mat))
        ref, _, norm = net.reference(q)
        with torch.no_grad():
            full = net.full(q, buffer)
            fast = net.read(q, buffer)
            z = net.full(q, torch.zeros_like(buffer))
            actual = w.combine(p, (full - z) / norm)
            expected = torch.tensor(np.asarray(wanted)[np.arange(128), t])
            checks[name] = float(abs(actual - expected).max())
            checks[name + "Full"] = float(abs((full - fast) / norm).max())
            records[name] = actual.tolist()
            buffer.zero_()
            checks[name + "Off"] = float(
                abs(w.combine(p, (net.read(q, buffer) - ref) / norm) - p).max()
            )
    assert all(v <= (1e-5 if k.endswith("Full") else 1e-6) for k, v in checks.items())
    return {
        "run": 1541,
        "source": doc["source"],
        "parent": lock,
        "predictions": predictions,
        "checks": checks,
        "steps": t.tolist(),
        "corruptMass": seal.digest(wrong.tolist()),
        "recorded": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lock", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(args.checkpoint, args.lock)
    seal.b.fresh.write(PATH, doc)
    print(seal.sha(PATH))
