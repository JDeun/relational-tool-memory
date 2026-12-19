"""R908. Replay existing signed witnesses to build full causal inputs without targets."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_gap_coverage as audit
import rtm_pair_gap_notice as notice
import torch

trial, b, ROOT = audit.trial, audit.b, audit.ROOT
pilot = audit.rep.base.pilot


def history():
    previous = b.fresh.read(ROOT / "rtm-autoresearch-877-manifest.json.gz")
    draws = previous["draws"][128:]
    current, _ = trial.published()
    for v in trial.inputs.VERSIONS:
        draws.extend(current["entries"][str(v)]["observation"]["histories"])
    assert len(draws) == 384
    return [row["observed"] for row in draws]


def states(weights, i, data, draws):
    traces, factors = [], []
    for run in pilot.study.RUNS:
        audit.provider.select_fixture(run)
        scopes = data["groups"][str(run)]
        records = {
            (s["split"], s["group"]): audit.provider.calibration_masks(
                s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
            )
            for s in scopes
        }
        for s in scopes:
            trace, c = pilot.pair.group(pilot.study.regime.ret, weights, s, records)
            traces.append(trace)
            factors.append(c)
    p, z = np.stack(traces)[:, pilot.pair.INDEX].transpose(3, 0, 1, 4, 2)
    raw = pilot.task.encode(p, z, np.asarray(factors))
    assert raw.shape == (32, 4, 64, 16)
    g = np.arange(32)
    h, a = (g + i + 4) % 4, (g // 4 + i + 4) % 2
    # Use only the pre-receipt joint distribution; omit the verified bit.
    q = raw[g, h, :, 8:].reshape(32, 64, 4, 2)
    q[a == 1] = q[a == 1][:, :, [0, 2, 1, 3]]
    mass = trial.periods.marginal(q.reshape(32, 64, 8), 0)
    x = np.stack(
        [trial.periods.states(m, *d) for m, d in zip(mass, draws, strict=True)]
    )
    return audit.score.gap.adjacent(x)


def earlier(version):
    file = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-inputs.json.gz")
    return np.asarray([r["x"] for r in file["sets"][4:]])


def prepare(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    draws = history()
    ref = {v: earlier(v) for v in (903, 906)}
    sets = []
    for i, v, arc in audit.sources():
        path = folder / f"r908-{v}.json.gz"
        with audit.active(v):
            data = arc["sealed"]["data"]
            rowkey = trial.digest(
                (arc["seal"], weights.digest, draws[32 * i : 32 * (i + 1)])
            )
            if path.exists():
                part = b.fresh.read(path)
                assert part["source"] == rowkey
                x = np.asarray(part["x"])
            else:
                x = states(weights, i, data, draws[32 * i : 32 * (i + 1)])
            for version, inputs in ((903, x), (906, notice.neutral(x))):
                np.testing.assert_array_equal(
                    inputs[:, :8].astype("f"), ref[version][i].astype("f")
                )
                np.testing.assert_allclose(
                    inputs[:, :8], ref[version][i], atol=1e-12, rtol=0
                )
            assert x.shape == (32, 64, 16) and np.isfinite(x).all() and x.min() >= 0
            np.testing.assert_array_equal(x[:, 1:, :8], x[:, :-1, 8:])
            if not path.exists():
                b.fresh.write(path, {"source": rowkey, "x": x.tolist()})
            sets.append({"version": v, "x": x.tolist()})
            print(v, trial.digest(sets[-1]), flush=True)
    result = {"run": 908, "sets": sets}
    b.fresh.write(folder / "r908.json.gz", result)
    print("Full input", trial.digest(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    prepare(parser.parse_args().folder)
