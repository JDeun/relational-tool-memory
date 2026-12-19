"""R1060. Replay all subsets of eight already signed recheck replies with fixed timing."""

import argparse
from pathlib import Path

import numpy as np
import rtm_age_score as score
import torch

b, root, digest = score.b, score.root, score.digest
source = score.forecast
audit, trial = source.audit, source.trial
PATH = root / "rtm-autoresearch-1060-replays.npz"


def check(steps, p, ref):
    assert (
        steps.shape == (8,)
        and np.all(np.diff(steps) > 0)
        and steps.min() >= 0
        and steps.max() < 64
    )
    assert p.shape == (256, 64) and p.min() >= 0 and p.max() <= 1
    np.testing.assert_allclose(p[-1], ref, atol=1e-10, rtol=0)
    ids = np.arange(256)
    for i, t in enumerate(steps):
        off = ids[(ids & (1 << i)) == 0]
        np.testing.assert_array_equal(p[off, :t], p[off + (1 << i), :t])


def replay(initial, rows, ledger, h):
    model = source.plan.select.state(initial)
    assert len(ledger) == 8 and len(rows) == 64
    steps = np.asarray(sorted(ledger))
    first = (model.fixed + model.waiting).numpy()
    prior = model.entry.sum(0)[0].numpy()
    items = [
        (obs.numpy(), base.numpy(), point, reported)
        for obs, base, point, reported in rows
    ]
    preds = []
    for mask in range(256):
        keep = {int(t): ledger[t] for i, t in enumerate(steps) if mask & (1 << i)}
        z = source.age.filter_age(first, prior, items, keep, model.error, h)
        preds.append(z[0, :, :, 1].sum(-1).clip(0, 1))
    return steps, np.stack(preds)


def refs():
    a = score.forecasts(score.frozen())
    p = a["pairs"]["age_both"].transpose(0, 3, 1, 2, 4).reshape(16, 8, 64)
    m = a["mixed"]["age_both"].reshape(4, 16, 64)
    return [*p, *m]


def chunk(folder, indices):
    h, _ = source.learn()
    h = h[3:4]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    items, key = trial.load()
    proof = b.fresh.read(source.PATH)
    assert key == proof["pairedSource"]
    raw = b.fresh.read(audit.inputs.PATH)
    assert digest(raw) == proof["mixedSource"] == audit.observations
    ref = refs()
    for i in indices:
        if i < 16:
            v = trial.versions[i]
            entry = items[str(v)]
            j, n, active = i % 4, 1, trial.rep.active
        else:
            v = audit.versions[i - 16]
            entry = raw["entries"][str(v)]
            j, n, active = i - 12, 2, audit.transfer.active
        with active(v):
            gen = source.plan.select.initial_states(
                weights, entry, j, [True] * (16 * n), n
            )
            count = 0
            for g, (initial, rows, ledger) in enumerate(gen):
                if not entry["matched"][g]:
                    continue
                path = folder / f"part-{i}-{count}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as part:
                        assert int(part["version"]) == v and int(part["row"]) == g
                        steps, p = part["steps"], part["p"]
                        np.testing.assert_array_equal(steps, sorted(ledger))
                else:
                    steps, p = replay(initial, rows, ledger, h)
                    check(steps, p, ref[i][count])
                    with path.open("xb") as handle:
                        np.savez_compressed(handle, version=v, row=g, steps=steps, p=p)
                check(steps, p, ref[i][count])
                count += 1
            assert count == 8 * n
            print(i, v, count, flush=True)


def combine(folder):
    assert not PATH.exists()
    times, output = [], []
    ref = refs()
    for i, v in enumerate((*trial.versions, *audit.versions)):
        for j, row in enumerate(ref[i]):
            with np.load(folder / f"part-{i}-{j}.npz", allow_pickle=False) as part:
                assert int(part["version"]) == v
                steps, p = part["steps"], part["p"]
                check(steps, p, row)
                times.append(steps)
                output.append(p)
    assert len(output) == 192
    with PATH.open("xb") as handle:
        np.savez_compressed(
            handle, steps=np.stack(times), p=np.stack(output), source=score.SOURCE
        )
    print(b.decoder.sha256_file(PATH), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--parts", type=int, nargs="+", choices=range(20))
    args = parser.parse_args()
    if args.parts:
        chunk(args.folder, args.parts)
    else:
        combine(args.folder)
