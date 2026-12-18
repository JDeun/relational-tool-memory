"""R1839. Fit and verify the cause tilt on identical retrievals and checks."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_tilt as variant
import torch

learn, exp, mem, net = variant.learn, variant.exp, variant.mem, variant.net


@torch.no_grad()
def evaluate(model, views, weights, times):
    output = []
    for k in variant.ARMS:
        w = weights.get(k, weights["internal"])
        scores = []
        start = perf_counter()
        for view in views:
            blocks = [
                variant.score(model, b, w, k) for b in view.flatten(0, 1).split(128)
            ]
            scores.append(torch.cat(blocks).reshape(8, -1, 4).numpy())
        times[k] = times.get(k, 0.0) + perf_counter() - start
        output.append(np.stack(scores))
        print(k, times[k], flush=True)
    w = weights["internal"]
    errors = []
    for i, view in enumerate(views):
        assert view.shape[1] in (896, 1792)
        idx = torch.arange(8) * (view.shape[1] // 8 - 1)
        sample = view[torch.arange(8), idx]
        z = net.corners(exp.writes(sample, w, "internal"))
        raw = model.full(z)
        reference = torch.from_numpy(output[0][i])[torch.arange(8), idx]
        delta = net.net.joint(raw) / model.scale[False]
        errors.extend(
            [
                (raw - model.logits(z)).abs().max().item(),
                (delta - reference).abs().max().item(),
            ]
        )
        assert max(errors) < 1e-8
        for k in ("no_episode", "no_relation"):
            for b in view.flatten(0, 1).split(128):
                parts = exp.writes(b, w, k)
                assert (
                    parts[:, :, :7] if k == "no_episode" else parts[:, :, -1]
                ).abs().max() == 0
            assert variant.score(model, sample, w, k).abs().max() < 1e-10
        assert (
            variant.score(model, sample, w, "internal") - reference
        ).abs().max() < 1e-10
    return np.stack(output), np.array(errors)


def prepare(path, bank, prior):
    rows, y = mem.inputs()

    def inputs(key):
        return learn.inputs(
            rows[key], rows["train"], y, bank[key + "Index"], bank[key + "Distance"]
        )

    _, after, _ = inputs("train")
    ctx = variant.context(rows["train"])
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start, "fit": {}, "read": {}}
    baseline = model.base.net.ordinary()
    weights = {}
    doc = {
        "names": np.array(variant.ARMS),
        "order": exp.order().numpy(),
        "states": learn.schedule().numpy(),
        "sources": np.array([learn.LOCK, exp.LOCK]),
    }
    for k in exp.KINDS:
        start = perf_counter()
        w, trace, grad = variant.fit(model, after, ctx, torch.from_numpy(y), k)
        times["fit"][k] = perf_counter() - start
        weights[k] = w
        doc[k + "W"] = w.numpy()
        doc[k + "Trace"] = trace
        doc[k + "Grad"] = np.array(grad)
        print("fit", k, times["fit"][k], flush=True)
    for key in mem.study.KEYS:
        before, after, pick = inputs(key)
        ref = prior[key][:, 1, :, 1]
        np.testing.assert_array_equal(ref, np.broadcast_to(pick, ref.shape))
        v, errors = evaluate(model, (before, after), weights, times["read"])
        assert v.shape == (6, 2, 8, 1792, 4) and np.isfinite(v).all()
        doc[key] = v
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
        and mem.data.seal.sha(learn.study.PATH) == learn.LOCK
    )
    with (
        np.load(mem.PATH, allow_pickle=False) as f,
        np.load(learn.study.PATH, allow_pickle=False) as prior,
    ):
        doc, times = prepare(Path(sys.argv[1]), f, prior)
    mem.head.io.save(doc, times, variant.PATH, variant.TIMES, 1839)
