"""R1062. Cross-fitted training replays and count-conditioned memory summaries."""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import rtm_age_interactions as orders
import torch

replay, b, size = orders.replay, orders.b, orders.size
direct = orders.limit.prior.direct
root, digest = direct.root, direct.digest
data = direct.old.data
source = data.source
PATH = root / "rtm-autoresearch-1062-inputs.json.gz"
RAW = root / "rtm-autoresearch-1062-training.npz"
EVAL = "4345922310fc892eb88159e672c29d3c2b3282ee63f0655e996c9a365083894e"


def earlier():
    base = b.fresh.read(data.PATH)
    assert digest(base) == direct.old.SOURCE
    return base


def train(folder, parts):
    base = earlier()
    run = source.plan.run
    archive, key = run.published()
    _, phase, k = source.prior.teacher.pairing()
    assert k == key == base["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    ref = 2 * np.array(base["train"]["x"]).reshape(2, 8, 8, 64, 2, 4, 2)[
        ..., 1, :, 1
    ].sum(-1)
    for i in parts:
        v = run.versions[i]
        rates = data.schedule(phase, i % 4)
        assert digest(rates.tolist()) == base["folds"][i]["schedule"]
        entry = archive["entries"][str(v)]
        j = 0
        with run.twins.active(v):
            for g, (initial, rows, ledger) in enumerate(
                source.plan.select.initial_states(weights, entry, i, [True] * 32, 2)
            ):
                if not entry["matched"][g]:
                    continue
                path = folder / f"train-{i}-{j}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as f:
                        assert int(f["row"]) == g and int(f["version"]) == v
                        t, p = f["steps"], f["p"]
                        np.testing.assert_array_equal(t, sorted(ledger))
                else:
                    t, p = replay.replay(initial, rows, ledger, rates[3:])
                    replay.check(t, p, ref[j // 8, i, j % 8])
                    with path.open("xb") as handle:
                        np.savez_compressed(handle, row=g, version=v, steps=t, p=p)
                replay.check(t, p, ref[j // 8, i, j % 8])
                j += 1
        assert j == 16
        print(v, j, flush=True)


def combine(folder):
    assert not RAW.exists()
    t = np.empty((2, 8, 8, 8), int)
    p = np.empty((2, 8, 8, 256, 64))
    for i, v in enumerate(source.plan.run.versions):
        for j in range(16):
            with np.load(folder / f"train-{i}-{j}.npz", allow_pickle=False) as f:
                assert int(f["version"]) == v
                t[j // 8, i, j % 8] = f["steps"]
                p[j // 8, i, j % 8] = f["p"]
    with RAW.open("xb") as handle:
        np.savez_compressed(
            handle,
            steps=t.reshape(-1, 8),
            p=p.reshape(-1, 256, 64),
            source=direct.old.SOURCE,
        )


def curve(p, steps):
    assert p.shape == (256, 64)
    result = np.stack([p[size == k].mean(0) for k in range(0, 9, 2)], axis=1)
    # At t only n past and present replies exist. Average the available
    # prefixes with their counts of indistinguishable future extensions.
    for n in range(9):
        sl = slice(steps[n - 1] if n else 0, steps[n] if n < 8 else 64)
        for j, k in enumerate(range(0, 9, 2)):
            weights = np.array(
                [
                    comb(8 - n, k - r) if 0 <= k - r <= 8 - n else 0
                    for r in size[: 1 << n]
                ]
            )
            assert weights.sum() == comb(8, k)
            now = weights @ p[: 1 << n, sl] / comb(8, k)
            np.testing.assert_allclose(result[sl, j], now, atol=1e-12, rtol=0)
    same = np.ptp(p, axis=0) == 0
    result[same] = p[0, same, None]
    np.testing.assert_array_equal(
        result[: steps[0]], np.broadcast_to(result[: steps[0], :1], (steps[0], 5))
    )
    return result


def encode(y):
    z = np.stack((y[..., :4], y[..., 1:]), axis=-2)
    return np.stack((1 - z, z), axis=-1).reshape(-1, 64, 16) / 8


def prepare():
    base = earlier()
    assert b.decoder.sha256_file(replay.PATH) == EVAL
    out = {}
    for label, path in (("train", RAW), ("held", replay.PATH)):
        with np.load(path, allow_pickle=False) as f:
            p, t = f["p"], f["steps"]
            assert str(f["source"]) == (
                direct.old.SOURCE if label == "train" else replay.score.SOURCE
            )
        if label == "held":

            def reorder(x):
                first = (
                    x[:128]
                    .reshape(2, 2, 4, 8, *x.shape[1:])
                    .transpose(0, 2, 3, 1, *range(4, x.ndim + 3))
                )
                return np.concatenate([first.reshape(x[:128].shape), x[128:]])

            p, t = reorder(p), reorder(t)
        refs = 2 * np.asarray(base[label]["x"])[..., 9::2].sum(-1)
        vals = []
        for pred, steps, ref in zip(p, t, refs, strict=True):
            replay.check(steps, pred, ref)
            vals.append(curve(pred, steps))
        x = encode(np.stack(vals))
        np.testing.assert_allclose(8 * x[..., 15], refs, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(x[:, 0, :8], x[:, 0, 8:])
        out[label] = {"x": x.tolist()}
    out["train"]["y"] = base["train"]["y"]
    return {
        "run": 1062,
        "source": direct.old.SOURCE,
        "evaluation": EVAL,
        "raw": b.decoder.sha256_file(RAW),
        "bridges": base["bridges"],
        "order": base["order"],
        **out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--parts", type=int, nargs="+", choices=range(8))
    args = parser.parse_args()
    if args.parts:
        train(args.folder, args.parts)
    else:
        assert not PATH.exists()
        if not RAW.exists():
            combine(args.folder)
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc), doc["raw"])
