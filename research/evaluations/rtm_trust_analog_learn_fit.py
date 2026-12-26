"""R1833. Frozen-model verification of slot posterior updates before evaluation."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_learn as study
import torch

exp, mem, net = study.exp, study.mem, study.trial.net


@torch.no_grad()
def evaluate(model, before, after, weights, times):
    values = []
    for k in study.ARMS:
        start = perf_counter()
        w = weights.get(k, weights["internal"])
        scores = []
        for x in (before, after):
            rows = torch.cat(
                [exp.score(model, b, w, k) for b in x.flatten(0, 1).split(128)]
            )
            scores.append(rows.reshape(8, -1).numpy())
        times[k] = times.get(k, 0.0) + perf_counter() - start
        values.append(np.stack(scores))
        print(k, times[k], flush=True)
    w = weights["internal"]
    errors = []
    for j, x in enumerate((before, after)):
        idx = torch.arange(8) * 223
        sample = x[torch.arange(8), idx]
        z = net.corners(exp.writes(sample, w, "internal"))
        raw = model.full(z)
        delta = exp.contrast(net.net.joint(raw)) / model.scale[False]
        ref = torch.from_numpy(values[0][j])[torch.arange(8), idx]
        errors.extend(
            [
                (raw - model.logits(z)).abs().max().item(),
                (delta - ref).abs().max().item(),
            ]
        )
        assert max(errors) < 1e-8
        for k in ("no_episode", "no_relation"):
            for b in x.flatten(0, 1).split(128):
                z = exp.writes(b, w, k)
                assert (
                    z[:, :, :7] if k == "no_episode" else z[:, :, -1]
                ).abs().max() == 0
            assert exp.score(model, sample, w, k).abs().max() < 1e-10
        assert (exp.score(model, sample, w, "internal") - ref).abs().max() < 1e-10
    return np.stack(values), np.array(errors)


def prepare(path, f, prior):
    rows, y = mem.inputs()

    def views(key):
        return study.inputs(
            rows[key], rows["train"], y, f[key + "Index"], f[key + "Distance"]
        )

    _, after, _ = views("train")
    ctx = mem.study.context(*rows["train"])
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start, "fit": {}, "read": {}}
    baseline = model.base.net.ordinary()
    weights = {}
    doc = {
        "names": np.array(study.ARMS),
        "order": exp.order().numpy(),
        "states": study.schedule().numpy(),
        "sources": np.array([study.LOCK, exp.LOCK]),
    }
    for k in exp.KINDS:
        start = perf_counter()
        w, trace, grad = study.fit(model, after, ctx, torch.from_numpy(y), k)
        times["fit"][k] = perf_counter() - start
        weights[k] = w
        doc[k + "W"] = w.numpy()
        doc[k + "Trace"] = trace
        doc[k + "Grad"] = np.array(grad)
        print("fit", k, times["fit"][k], flush=True)
    for key in mem.study.KEYS:
        before, after, pick = views(key)
        ref = prior[key][:, 1, :, 1]
        np.testing.assert_array_equal(ref, np.broadcast_to(pick, ref.shape))
        values, errors = evaluate(model, before, after, weights, times["read"])
        assert values.shape == (6, 2, 8, 1792) and np.isfinite(values).all()
        doc[key] = values
        doc[key + "Checks"] = errors
        print(key, errors, flush=True)
    assert baseline.shape == (6, 248320) and torch.equal(
        baseline, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    assert (
        mem.data.seal.sha(mem.PATH) == exp.LOCK
        and mem.data.seal.sha(study.study.PATH) == study.LOCK
    )
    with (
        np.load(mem.PATH, allow_pickle=False) as f,
        np.load(study.study.PATH, allow_pickle=False) as prior,
    ):
        doc, times = prepare(Path(sys.argv[1]), f, prior)
    mem.head.io.save(doc, times, study.PATH, study.TIMES, 1833)
