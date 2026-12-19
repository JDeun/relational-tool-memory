"""R5130–5133. Match two observation flags and replace only the second Qwen write."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_odds_predict as pred
import torch

REG = "9e6b93b4d1270dee1d0ff303167927f4715a5117"
ROOT = pred.ROOT
NAMES = ("internal", "relationOff", "swapped", "restored", "direct", "directSwap")
ARMS = ("Qwen4388", "Qwen4476")
dual = pred.dual
model = pred.model


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{5130 + i}-gate-replace.npz"


def read_inputs(i):
    arrays = []
    source = []
    with np.load(pred.NORMAL) as f:
        normal = dict(f)
    assert pred.sha(pred.NORMAL) == pred.NORMAL_LOCK
    for name, archive in (
        ("4531-short-commitment", pred.base),
        ("4912-odds-commitment", pred),
    ):
        p = archive.output(i)
        seal = json.loads((ROOT / f"rtm-autoresearch-{name}.json").read_text())
        digest = pred.sha(p)
        assert seal["files"]["research/results/" + p.name] == digest
        source.append(digest)
        with np.load(p) as z:
            np.testing.assert_array_equal(pred.locks(), z["weights"])
            assert str(z["normal"]) == pred.NORMAL_LOCK
            arrays.append(z["x"])
    donor, original = arrays
    rng = np.random.default_rng(513001 + i)
    idx = np.full(len(original), -1, dtype=np.int64)
    for bit in (0, 1):
        for seen in (0, 1):
            ok, other = [
                np.flatnonzero((d[:, 9] == bit) & (d[:, 14] == seen))
                for d in (original, donor)
            ]
            assert len(other)
            idx[ok] = rng.choice(other, len(ok), replace=True)
    assert idx.min() >= 0
    np.testing.assert_array_equal(original[:, [9, 14]], donor[idx][:, [9, 14]])
    x, y = [
        torch.from_numpy(pred.transform(d, normal)).reshape(-1, 2, 8)
        for d in (original, donor[idx])
    ]
    swap = x.clone()
    swap[:, 1] = y[:, 1]
    assert torch.equal(swap[:, 0], x[:, 0]) and torch.equal(swap[:, 1], y[:, 1])
    assert not torch.equal(x, swap)
    return source, x, y, swap, idx


@torch.no_grad()
def run(reader, i, folder):
    dest = path(i, folder)
    assert not dest.exists()
    sources, x, y, swap, idx = read_inputs(i)
    with np.load(pred.output(i)) as d:
        baseline = d["scores"]
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    records = np.empty((2, 5, 6, len(x), 2))
    times = np.empty((2, 5, 6))
    for a, train in enumerate(pred.MODELS[:2]):
        for j, seed in enumerate(dual.train.SEEDS):
            with np.load(train.output(seed)) as f:
                wi, wd = (
                    torch.from_numpy(f["w_" + mode]) for mode in ("internal", "direct")
                )
            for w in (wi, wd):
                p, q, r = [model.write(z, w) for z in (x, y, swap)]
                torch.testing.assert_close(r[..., 0], p[..., 0], rtol=0, atol=1e-12)
                torch.testing.assert_close(r[..., 1], q[..., 1], rtol=0, atol=1e-12)
            for k, name in enumerate(NAMES):
                data = swap if name in ("swapped", "directSwap") else x
                if name.startswith("direct"):
                    kind, w = "direct", wd
                else:
                    kind, w = (
                        ("relationOff" if name == "relationOff" else "internal"),
                        wi,
                    )
                start = perf_counter()
                scores = torch.cat(
                    [dual.read(reader, b, w, kind) for b in data.split(256)]
                )
                times[a, j, k] = perf_counter() - start
                records[a, j, k] = scores.numpy()
            rec = records[a, j]
            assert abs(rec[0] - baseline[a, j, 0]).max() < 1e-8
            assert abs(rec[4] - baseline[a, j, 1]).max() < 1e-8
            assert abs(rec[1]).max() < 1e-8 and abs(rec[3] - rec[0]).max() < 1e-12
            assert np.isfinite(rec).all()
            print(i, ARMS[a], seed, times[a, j].round(4), flush=True)
    assert torch.equal(before, reader.base.net.ordinary())
    model.save(
        dest,
        {
            "registration": np.array(REG),
            "run": np.array(5130 + i),
            "arms": np.array(ARMS),
            "names": np.array(NAMES),
            "source": np.array(sources),
            "indices": idx,
            "scores": records,
            "seconds": times,
            "ordinary": np.array([6, 0]),
            "weights": pred.locks()[:2],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--folder", default=ROOT, type=Path)
    parser.add_argument(
        "--panels", nargs="+", type=int, choices=range(4), default=range(4)
    )
    if not __debug__:
        parser.error("Assertions required")
    args = parser.parse_args()
    torch.set_num_threads(4)
    reader = model.net.Reader(args.model)
    for i in args.panels:
        run(reader, i, args.folder)
