"""R1743. Run the original stopping weights on fresh signed observations."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_stop as fit
import rtm_trust_cause_stop_panel as panel
import torch

early, seal = fit.early, fit.seal
sha, root = seal.sha, seal.root
WEIGHTS = "a271c3c76afa5e352adc8dcb679b5ed9a5724f301c4c5bc8fe9de57e18f9167e"
PATH = root / "rtm-autoresearch-1743-stop.npz"
TIMES = root / "rtm-autoresearch-1743-times.json"
NAMES = early.NAMES + fit.fit.ARMS


def inputs():
    doc = panel.b.fresh.read(panel.OBS)
    items = doc["entries"]
    assert (
        tuple(it["version"] for it in items) == panel.VERSIONS
        and doc["priorCount"] == 160000
    )
    ids = [a for it in items for a in panel.prev.panel.attempts(it)]
    assert (
        len(set(ids)) == len(ids) == 16384 and panel.digest(sorted(ids)) == doc["ids"]
    )
    with np.load(panel.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == panel.digest(doc)
        q, z, latest = f["weight"], f["joint"], f["latest"]
    check = latest == np.arange(64)
    n = np.cumsum(check, axis=1) - 1
    assert z.shape == (3, 256, 64, 4, 2) and q.shape == (2, 256, 64)
    assert (check.sum(1) == 8).all() and (q[:, n >= 0] > 0).all()
    np.testing.assert_array_equal(
        latest, np.maximum.accumulate(np.where(check, np.arange(64), -1), 1)
    )
    p = z[..., 1].sum(-1)
    np.testing.assert_allclose(q.sum(0), (n >= 0).astype(float), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        (q * p[:2]).sum(0)[n >= 0], p[2][n >= 0], rtol=0, atol=1e-10
    )
    return doc, (check, n, q, p, z)


def limits():
    assert sha(early.PATH) == fit.LOCK
    train = early.opportunities(early.read(True))
    out = early.thresholds(train)
    with np.load(early.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["limits"], np.concatenate(out, axis=1))
        np.testing.assert_array_equal(f["mass"], early.MASS)
    return out


def choices(data, values):
    wait = limits()
    direct = early.select(early.opportunities(data), wait).transpose(2, 0, 1)
    _, margin = fit.features(data, wait)
    np.testing.assert_array_equal(direct[0], fit.choose(margin))
    extra = np.stack(
        [fit.choose(margin + fit.expand(v.reshape(2, 256, 8))) for v in values]
    )
    out = np.concatenate((direct, extra))
    assert out.shape == (len(NAMES), 256, 256)
    for name in ("no_episode", "no_relation"):
        np.testing.assert_array_equal(out[NAMES.index(name)], direct[0])
    for t in range(8):
        prefix = out.reshape(len(NAMES), 256, 2 ** (t + 1), -1)
        assert ((prefix <= t) == (prefix[:, :, :, :1] <= t)).all()
    return out


def prepare(path):
    doc, data = inputs()
    assert sha(fit.PATH) == WEIGHTS
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.fit.ARMS and str(f["source"]) == fit.LOCK
        matrices = dict(zip(fit.net.KINDS, torch.from_numpy(f["matrix"]), strict=True))
    rows, _ = fit.features(data, limits())
    x = rows.reshape(2, -1, 16)
    start = perf_counter()
    reader = fit.net.Reader(path)
    times = {"model": perf_counter() - start}
    before = reader.base.net.ordinary()
    values, times["read"] = fit.fit.infer(reader, x, matrices)
    ids, errors = fit.verify(reader, x, matrices["internal"], values)
    selected = choices(data, values)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "source": np.array(sha(panel.PATH)),
        "archive": np.array(panel.digest(doc)),
        "weights": np.array(WEIGHTS),
        "names": np.array(NAMES),
        "offset": values.numpy(),
        "chosen": selected,
        "ids": ids.numpy(),
        "checkNames": np.array(list(errors)),
        "checks": np.array(list(errors.values())),
        "ordinary": np.array([6, 248320, 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.fit.hist.train.training.trial.fit.save(doc, times, PATH, TIMES, 1743)
