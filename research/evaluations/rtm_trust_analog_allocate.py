"""R1851. Score both possible outcomes of the one historical integrity check."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_likelihood as fit
import torch

run, learn, mem = fit.aux.run, fit.aux.learn, fit.mem
trial = learn.trial
LOCK = "e01001b238a750ed9288cff8053be8fbbbf2402087d865b51b7be7272b40759a"
PATH = mem.data.root / "rtm-autoresearch-1851-allocation.npz"
TIMES = mem.data.root / "rtm-autoresearch-1851-times.json"


def variants(current, opposite, shown, m, code):
    # No access to the true fault index here.
    belief = learn.study.posterior(shown, m, 0.5)
    pick = belief[..., 1:].argmax(-1)
    prob = np.take_along_axis(belief[..., 1:], pick[..., None], axis=-1)[..., 0]
    assert prob.min() > 0 and prob.max() < 1
    views = []
    for answer in (False, True):
        revised = learn.update(belief, pick, np.full(pick.shape, answer))
        a = learn.encode(current, opposite, revised)
        a[..., 64:] = torch.from_numpy(code)
        views.append(a)
    p = torch.from_numpy(prob[..., None])
    mean = learn.encode(current, opposite, belief)
    mean[..., 64:] = torch.from_numpy(code)
    torch.testing.assert_close(
        (1 - p) * views[0] + p * views[1], mean, atol=1e-12, rtol=0
    )
    return views, prob, pick


def inputs(pair, training, y, index, dist):
    clean, alt = trial.make(pair, learn.exp.episodes(training, y), index, dist)
    current = torch.stack([trial.combine(clean, alt, k) for k in trial.MASKS[:8]])
    opposite = torch.stack([trial.combine(alt, clean, k) for k in trial.MASKS[:8]])
    m = training[0][2, ..., 1::2].sum(-1).ravel()[index]
    shown = np.logical_xor(y[index].astype(bool), trial.MASKS[:8, None, :])
    views, prob, pick = variants(current, opposite, shown, m, fit.encode(pair)[0])
    hit = np.take_along_axis(shown != y[index][None], pick[..., None], axis=-1)[..., 0]
    _, actual, ref = fit.inputs(pair, training, y, index, dist)
    np.testing.assert_array_equal(pick, ref)
    assert torch.equal(
        torch.where(torch.from_numpy(hit[..., None]), views[1], views[0]), actual
    )
    return views, prob, pick, hit


def prepare(path):
    sha = mem.data.seal.sha
    assert sha(fit.PATH) == LOCK and sha(mem.PATH) == learn.exp.LOCK
    rows, y = mem.inputs()
    start = perf_counter()
    model = run.net.Reader(path)
    times = {"model": perf_counter() - start, "read": {}}
    baseline = model.base.net.ordinary()
    doc = {"source": np.array(LOCK), "names": np.array(fit.tilt.ARMS)}
    with (
        np.load(mem.PATH, allow_pickle=False) as bank,
        np.load(fit.PATH, allow_pickle=False) as old,
    ):
        weights = {k: torch.from_numpy(old[k + "W"]) for k in learn.exp.KINDS}
        for key in mem.study.KEYS:
            views, p, pick, hit = inputs(
                rows[key], rows["train"], y, bank[key + "Index"], bank[key + "Distance"]
            )
            v, errors = run.evaluate(model, views, weights, times["read"])
            actual = np.where(hit[..., None], v[:, 1], v[:, 0])
            np.testing.assert_array_equal(actual, old[key][:, 1])
            doc[key] = v
            doc[key + "Checks"] = errors
            doc[key + "Prob"] = p
            doc[key + "Pick"] = pick
            print(key, errors, flush=True)
    assert baseline.shape == (6, 248320) and torch.equal(
        baseline, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1851)
