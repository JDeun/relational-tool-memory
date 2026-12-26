"""R915. Replay rival error rates from the first response through the last target."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_recheck as checks
import torch

audit, ret, trial, b = checks.audit, checks.ret, checks.trial, checks.b
RATES = (0.01, 0.05, 0.125, 0.5)


def group(weights, s, records, h, a, t):
    source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
    steps = ret.rel.schedule(inputs)
    assert len(source.visible) == 32 and len(steps) == 8
    assert set(steps) == {i for i, row in enumerate(s["rows"]) if "degraded" in row}
    ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in steps}
    split, g = s["split"], s["group"]
    u, v = checks.replay.pair.PAIRS[h]
    selected = [records[split, (g + 3 * u) % 8][0], records[split, (g + 5 * v) % 8][1]]
    prior = weights.prior
    other = weights.posterior([selected[1 - a]])[0]
    first = weights.posterior([selected[a]])[0] if t else prior
    product = first * other / prior
    z = product.sum()
    paths = []
    for error in RATES:
        models = [
            ret.rel.learn.noise.NoisyFilter(start, prior, error=error)
            for start in (first, product / z)
        ]
        w = first.new_tensor([1.0, float(z)])
        states = []
        for i, row in enumerate(inputs[2]):
            joint = torch.stack(
                [checks.replay.causes.factor(m, *row, ledger.get(i)) for m in models]
            )
            w = w * torch.stack([m.normalizer for m in models])
            states.append(
                torch.cat([(w / w.sum() @ joint.flatten(1)), w.sum().log().view(1)])
            )
            w /= w.sum()
        path = torch.stack(states)
        path[:, 6] = path[:, 6].cumsum(0)
        paths.append(path)
    return torch.stack(paths, 1).numpy()


def build(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    mass, t, _, _, _, ref = checks.geometry.inputs()
    base = np.where(
        t[..., None, None, None], mass[..., 1, :, :], mass[..., 0, :, :]
    ).reshape(12, 32, 64, 6)
    rows = []
    for i, v, arc in audit.sources():
        path = folder / f"r915-{v}.json.gz"
        key = trial.digest((arc["seal"], weights.digest, ref["inputs"], RATES))
        if path.exists():
            part = b.fresh.read(path)
            assert part["source"] == key
        else:
            values = []
            with audit.active(v):
                h, a, selected = audit.assignment(i, arc["sealed"])
                np.testing.assert_array_equal(selected, t.reshape(12, 32)[i])
                for run in checks.replay.pilot.study.RUNS:
                    audit.provider.select_fixture(run)
                    scopes = arc["sealed"]["data"]["groups"][str(run)]
                    records = {
                        (s["split"], s["group"]): audit.provider.calibration_masks(
                            s["meta"],
                            s["events"] + [s["donor"]],
                            s["split"],
                            s["group"],
                        )
                        for s in scopes
                    }
                    for s in scopes:
                        j = len(values)
                        values.append(
                            group(weights, s, records, h[j], a[j], selected[j])
                        )
            part = {"version": v, "source": key, "rows": np.stack(values).tolist()}
        arr = np.asarray(part["rows"])
        assert arr.shape == (32, 64, 4, 7) and np.isfinite(arr).all()
        np.testing.assert_allclose(arr[..., 0, :6], base[i], atol=1e-10, rtol=0)
        np.testing.assert_allclose(arr[..., :6].sum(-1), 1, atol=1e-12, rtol=0)
        if not path.exists():
            b.fresh.write(path, part)
        rows.append(part)
        print(v, trial.digest(part), flush=True)
    data = {"run": 915, "rates": RATES, "inputs": ref["inputs"], "sets": rows}
    b.fresh.write(folder / "r915.json.gz", data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
