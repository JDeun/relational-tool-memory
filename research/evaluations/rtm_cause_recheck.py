"""R913. Score the immediate value of an already signed check under both responses."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_gap_causes as replay
import rtm_pair_gap_geometry as geometry
import torch

audit, ret, trial, b = replay.audit, replay.ret, replay.trial, replay.b


def branches(law, point, error):
    signal = ((torch.arange(16) >> point) & 1).double()
    likelihood = error + (1 - 2 * error) * signal
    positive = law * likelihood
    joint = torch.stack([law - positive, positive])
    response = joint.sum(1)
    pred = joint[:, 1::2].sum(1) / response
    prior = law[1::2].sum()
    torch.testing.assert_close(response @ pred, prior, rtol=0, atol=1e-12)
    variance = response @ (pred - prior).square()
    assert 0 <= variance <= prior * (1 - prior) + 1e-12
    return float(prior), float(variance), response.tolist(), pred.tolist()


def group(weights, s, records, h, a, t):
    source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
    steps = ret.rel.schedule(inputs)
    assert len(source.visible) == 32 and len(steps) == 8
    assert set(steps) == {i for i, row in enumerate(s["rows"]) if "degraded" in row}
    split, g = s["split"], s["group"]
    u, v = replay.pair.PAIRS[h]
    selected = [records[split, (g + 3 * u) % 8][0], records[split, (g + 5 * v) % 8][1]]
    prior = weights.prior
    other = weights.posterior([selected[1 - a]])[0]
    first = weights.posterior([selected[a]])[0] if t else prior
    product = first * other / prior
    z = product.sum()
    models = [ret.rel.learn.FIXED(start, prior) for start in (first, product / z)]
    w = first.new_tensor([1.0, float(z)])
    results = []
    for i, (obs, base, point, reported) in enumerate(inputs[2]):
        for m in models:
            m.observe(obs, base)
        reply = None
        if i in steps:
            law = w @ torch.stack([m.shared + m.fault for m in models])
            p, gain, response, pred = branches(law / law.sum(), point, models[0].error)
            reply = ret.rel.checks.read(source, i, "degraded")
            results.append([i, reported, reply, p, gain, *response, *pred])
        mass = torch.stack([m.finish(point, reported, reply)[0] for m in models])
        w = w * torch.stack([m.normalizer for m in models])
        w /= w.sum()
        if reply is not None:
            assert abs(float(w @ mass[:, 1::2].sum(1)) - pred[reply]) < 1e-10
    return results


def build(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    mass, t, _, _, _, ref = geometry.inputs()
    base = np.where(
        t[..., None], mass[..., 1, :, 1].sum(-1), mass[..., 0, :, 1].sum(-1)
    ).reshape(12, 32, 64)
    rows = []
    for i, v, arc in audit.sources():
        path = folder / f"r913-{v}.json.gz"
        key = trial.digest((arc["seal"], weights.digest, ref["inputs"]))
        if path.exists():
            part = b.fresh.read(path)
            assert part["source"] == key
        else:
            values = []
            with audit.active(v):
                h, a, selected = audit.assignment(i, arc["sealed"])
                np.testing.assert_array_equal(selected, t.reshape(12, 32)[i])
                for run in replay.pilot.study.RUNS:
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
            part = {"version": v, "source": key, "rows": values}
        arr = np.asarray(part["rows"])
        assert arr.shape == (32, 8, 9)
        after = np.where(arr[..., 2] == 1, arr[..., 8], arr[..., 7])
        np.testing.assert_allclose(
            np.take_along_axis(base[i], arr[..., 0].astype(int), -1),
            after,
            atol=1e-10,
            rtol=0,
        )
        if not path.exists():
            b.fresh.write(path, part)
        rows.append(part)
        print(v, trial.digest(part), flush=True)
    data = {"run": 913, "inputs": ref["inputs"], "sets": rows}
    b.fresh.write(folder / "r913.json.gz", data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
