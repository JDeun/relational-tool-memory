"""R1836. Score each single verification independently with frozen writes."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_learn as learn
import torch

mem, exp, trial = learn.mem, learn.exp, learn.trial
LOCK = "bb144e94f5b8f2fb312693249564e8885bb7aef037b46f7adba4c5969bb5127f"
PATH = mem.data.root / "rtm-autoresearch-1836-locations.npz"
TIMES = mem.data.root / "rtm-autoresearch-1836-times.json"


def counterfactuals(pair, training, y, index, dist):
    clean, alt = trial.make(pair, exp.episodes(training, y), index, dist)
    current = torch.stack([trial.combine(clean, alt, k) for k in trial.MASKS[:8]])
    opposite = torch.stack([trial.combine(alt, clean, k) for k in trial.MASKS[:8]])
    m = training[0][2, ..., 1::2].sum(-1).ravel()[index]
    shown = np.logical_xor(y[index].astype(bool), trial.MASKS[:8, None, :])
    belief = learn.study.posterior(shown, m, 0.5)
    for j in range(7):
        pick = np.full(belief.shape[:2], j)
        wrong = shown[..., j] != y[index][None, :, j]
        revised = learn.update(belief, pick, wrong)
        x = learn.encode(current, opposite, revised)
        assert torch.equal(x[j + 1], clean)
        assert np.all(wrong[j + 1]) and wrong.sum() == len(clean)
        yield x


@torch.no_grad()
def predict(model, w, rows, y, key, f, old):
    choices = f[key + "Index"]
    distance = f[key + "Distance"]
    _, ref, pick = learn.inputs(rows[key], rows["train"], y, choices, distance)
    out = []
    errors = []
    seconds = 0.0
    for j, x in enumerate(
        counterfactuals(rows[key], rows["train"], y, choices, distance)
    ):
        assert torch.equal(ref[pick == j], x[pick == j])
        start = perf_counter()
        s = torch.cat(
            [exp.score(model, b, w, "internal") for b in x.flatten(0, 1).split(128)]
        ).reshape(8, -1)
        seconds += perf_counter() - start
        out.append(s.numpy())
        i = j * 241
        z = trial.net.corners(exp.writes(x[:, i], w, "internal"))
        raw = model.full(z)
        delta = exp.contrast(trial.net.net.joint(raw)) / model.scale[False]
        errors.append(
            [
                (raw - model.logits(z)).abs().max().item(),
                (delta - s[:, i]).abs().max().item(),
            ]
        )
        assert max(errors[-1]) < 1e-8
        print(key, j, seconds, flush=True)
    a = np.stack(out)
    # Same raw forecast if the single error was located.
    for j in range(7):
        np.testing.assert_array_equal(a[j, j + 1], a[0, 1])
    selected = np.take_along_axis(a, pick[None], 0)[0]
    np.testing.assert_array_equal(selected, old[key][0, 1])
    return a, np.array(errors), seconds


def prepare(path):
    assert (
        mem.data.seal.sha(learn.PATH) == LOCK
        and mem.data.seal.sha(mem.PATH) == exp.LOCK
    )
    rows, y = mem.inputs()
    start = perf_counter()
    model = trial.net.Reader(path)
    times = {"model": perf_counter() - start}
    baseline = model.base.net.ordinary()
    doc = {"source": np.array(LOCK)}
    with (
        np.load(mem.PATH, allow_pickle=False) as f,
        np.load(learn.PATH, allow_pickle=False) as old,
    ):
        w = torch.from_numpy(old["internalW"])
        for key in mem.study.KEYS:
            doc[key], doc[key + "Errors"], times[key] = predict(
                model, w, rows, y, key, f, old
            )
    assert baseline.shape == (6, 248320) and torch.equal(
        baseline, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1836)
