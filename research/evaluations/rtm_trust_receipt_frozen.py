"""R1809. Reuse published weights for the independent local observation trial."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_receipt_holdout as panel
import rtm_trust_receipt_objective_score as score
import torch

trial, tool, data = score.trial, score.tool, score.data
head = trial.head
sha = data.seal.sha
LOCK = "0e04210a62770c7416087ceadc405f6514d4de0c33126bbe7a1f3af540c06905"
PATH = panel.root / "rtm-autoresearch-1809-frozen.npz"
TIMES = panel.root / "rtm-autoresearch-1809-times.json"


def inputs():
    doc = panel.b.fresh.read(panel.OBS)
    assert (
        doc["run"] == 1809
        and tuple(v["version"] for v in doc["entries"]) == panel.VERSIONS
    )
    ids = [a for item in doc["entries"] for a in panel.prev.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == doc["ids"]
    )
    assert doc["priorCount"] == 176384
    with np.load(panel.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == panel.digest(doc)
        latest = f["latest"]
        check = latest == np.arange(64)
        np.testing.assert_array_equal(
            latest, np.maximum.accumulate(np.where(check, np.arange(64), -1), axis=1)
        )
        steps, z, q = data.extract(latest, f["joint"], f["weight"])
    return doc, steps, z, q


def weights():
    result = []
    for path, lock, kinds, names in (
        (head.PATH, tool.LOCK, head.KINDS, head.NAMES),
        (trial.PATH, LOCK, trial.KINDS, trial.NAMES),
    ):
        assert sha(path) == lock
        with np.load(path, allow_pickle=False) as f:
            assert tuple(f["names"]) == names
            result.append({k: torch.from_numpy(f[k + "W"]) for k in kinds})
    return result


def references(base):
    assert sha(score.transfer.PATH) == score.EXTRA
    with np.load(score.transfer.PATH, allow_pickle=False) as t:
        assert str(t["newFitOn"]) == "old"
        return np.stack(
            [
                score.transfer.apply(p, b)
                for p, b in zip(base, t["newParams"], strict=True)
            ]
        )


@torch.no_grad()
def infer(model, z, q, past, current):
    x = head.encode(z)
    ctx = trial.context(z, q)
    t = {}
    prev = []
    outputs = []
    offsets = []
    for k in head.NAMES:
        start = perf_counter()
        pred = torch.cat(
            [
                head.predict(model, b, past.get(k, past["internal"]), k)
                for b in x.split(128)
            ]
        )
        prev.append(pred.numpy().reshape(2, 256, 7))
        t["base_" + k] = perf_counter() - start
    base, err = tool.forecast(z, q, np.stack(prev))
    for k in trial.NAMES:
        start = perf_counter()
        p, s = trial.read(model, x, ctx, current.get(k, current["internal"]), k)
        t[k] = perf_counter() - start
        outputs.append(p)
        offsets.append(s)
    for k in ("off", "no_episode", "no_relation"):
        np.testing.assert_allclose(prev[head.NAMES.index(k)], 0.5, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            outputs[trial.NAMES.index(k)],
            base[:, tool.NAMES.index("weight")],
            rtol=0,
            atol=1e-10,
        )
    for w, saved in ((past["internal"], prev[0]), (current["internal"], offsets[0])):
        fresh = torch.cat(
            [trial.correction(model, b, w, "internal") for b in x.split(128)]
        )
        if w is past["internal"]:
            fresh = fresh.sigmoid()
        np.testing.assert_array_equal(fresh.numpy().reshape(2, 256, 7), saved)
    checks = np.array([head.check(model, x, v["internal"]) for v in (past, current)])
    return {
        "prob": np.stack(prev),
        "offset": np.stack(offsets),
        "pred": np.concatenate([base, np.stack(outputs, axis=1)], axis=1),
        "reference": references(base),
        "checks": checks,
        "bayes": err,
    }, t


def prepare(path):
    doc, steps, z, q = inputs()
    past, current = weights()
    start = perf_counter()
    model = head.Reader(path)
    init = perf_counter() - start
    before = model.base.net.ordinary()
    out, t = infer(model, z, q, past, current)
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    return out | {
        "ordinary": np.array([6, 248320, 0]),
        "steps": steps,
        "names": np.array(score.NAMES),
        "rates": np.array(tool.RATES),
        "archive": np.array(panel.digest(doc)),
        "inputs": np.array(sha(panel.PATH)),
        "weights": np.array([tool.LOCK, LOCK, score.EXTRA]),
    }, {"model": init, "read": t}


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    head.io.save(doc, times, PATH, TIMES, 1809)
