"""R1822. Matched training and restoration checks for retrieved writes."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_write as exp
import rtm_trust_cause_slot_net as net
import torch

mem = exp.mem


@torch.no_grad()
def evaluate(model, inputs, weights, pair, key, times):
    scores = []
    ps = []
    ref = inputs("internal")
    for k in exp.NAMES:
        x = inputs(k) if k in ("masked", "damaged") else ref
        w = weights.get(k, weights["internal"])
        start = perf_counter()
        s = torch.cat([exp.score(model, a, w, k) for a in x.split(128)])
        times[k] = times.get(k, 0.0) + perf_counter() - start
        if k in ("no_episode", "no_relation"):
            assert s.abs().max() < 1e-10
        ps.append(exp.forecast(pair, s))
        scores.append(s.numpy())
    w = weights["internal"]
    replay = inputs("internal")
    assert torch.equal(ref, replay)
    original = torch.cat(
        [exp.score(model, a, w, "internal") for a in replay.split(128)]
    )
    np.testing.assert_array_equal(original.numpy(), scores[0])
    z = exp.writes(ref[::224], w, "internal")
    raw = model.full(net.corners(z))
    offset = exp.contrast(net.net.joint(raw)) / model.scale[False]
    checks = np.array(
        [
            (raw - model.logits(net.corners(z))).abs().max().item(),
            (offset - original[::224]).abs().max().item(),
        ]
    )
    assert checks.max() <= 1e-8
    print(key, checks, flush=True)
    return {
        key: np.stack(ps, 1),
        key + "Score": np.stack(scores),
        key + "Checks": checks,
    }


def prepare(path, f):
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start, "fit": {}, "read": {}}
    before = model.base.net.ordinary()
    rows, y = mem.inputs()
    bank = exp.episodes(rows["train"], y)

    def inputs(key, kind):
        return exp.assemble(
            rows[key], bank, f[key + "Index"], f[key + "Distance"], kind
        )

    steps = exp.order()
    x = inputs("train", "internal")
    ctx = mem.study.context(*rows["train"])
    doc = {
        "names": np.array(exp.NAMES),
        "source": np.array(exp.LOCK),
        "order": steps.numpy(),
        "probe": np.array(net.probe(model)),
    }
    weights = {}
    for k in exp.KINDS:
        start = perf_counter()
        w, trace, grad = exp.fit(model, x, ctx, torch.from_numpy(y), steps, k)
        times["fit"][k] = perf_counter() - start
        weights[k] = w
        doc[k + "W"] = w.numpy()
        doc[k + "Trace"] = trace
        doc[k + "Grad"] = np.array(grad)
        print(k, times["fit"][k], flush=True)
    for key in mem.study.KEYS:
        doc.update(
            evaluate(
                model,
                lambda k, key=key: inputs(key, k),
                weights,
                rows[key],
                key,
                times["read"],
            )
        )
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    assert mem.data.seal.sha(mem.PATH) == exp.LOCK
    with np.load(mem.PATH, allow_pickle=False) as f:
        doc, times = prepare(Path(sys.argv[1]), f)
    mem.head.io.save(doc, times, exp.PATH, exp.TIMES, 1822)
