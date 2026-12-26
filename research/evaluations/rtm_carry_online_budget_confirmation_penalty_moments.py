"""R5525. Training-only sufficient statistics for forty excess-loss penalties."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_span as prev
import torch

r, g = prev.r, prev.g
D = g.D
REG = "042ee875fdf663800855cc0e5b6d477e77fe31fa"
LOCK = "a2078629cc3f3b64ee30d8962359a2e4cb9ce4edc043e6cd3a3962332cecbbf5"
DEST = r.source.ROOT / "rtm-autoresearch-5525-confirmation-moments.npz"


def windows(stats, z, a, w, y, sel, t):
    """Aggregate masked rows for each error rate. Do not divide by four here."""
    if stats.shape[:4] != (2, 2, 2, 5) or t not in (0, 1):
        raise ValueError("Unexpected window layout")
    masks = sel[8:].reshape(2, 6, -1)[:, 1:]
    features = z.flatten(0, 1)
    wt = torch.from_numpy(w.reshape(2, -1))
    residual = torch.from_numpy((y - a).ravel())
    for env in range(2):
        for k in range(5):
            ids = np.flatnonzero(masks[env, k])
            if not len(ids):
                continue
            ix = torch.from_numpy(
                (ids + np.arange(z.shape[0])[:, None] * len(y)).ravel()
            )
            x = features.index_select(0, ix)
            mass = wt.index_select(1, ix)
            response = residual.index_select(0, ix)
            for err in range(2):
                weighted = x.T * mass[err]
                out = stats[env, t, err, k]
                out[:, :-1] += (weighted @ x).numpy()
                out[:, -1] += (weighted @ response).numpy()


class Training(prev.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.windowStats = np.zeros((4, 6, 2, 2, 2, 5, D, D + 1))

    def accumulate(self, fold, n, x, a, w, y, sel, t):
        super().accumulate(fold, n, x, a, w, y, sel, t)
        windows(self.windowStats[fold, n], x, a, w, y, sel, t)


def pack(stats):
    row, col = np.triu_indices(stats.shape[-2])
    diff = np.max(np.abs(stats[..., :-1] - stats[..., :-1].swapaxes(-1, -2)))
    assert diff < 1e-10
    return np.concatenate([stats[..., row, col], stats[..., -1]], -1)


def unpack(data, d=D):
    row, col = np.triu_indices(d)
    if data.shape[-1] != len(row) + d or not np.isfinite(data).all():
        raise ValueError("Unexpected triangle")
    stats = np.empty((*data.shape[:-1], d, d + 1))
    stats[..., row, col] = stats[..., col, row] = data[..., :-d]
    stats[..., -1] = data[..., -d:]
    return stats


def counts(labs):
    by_panel = np.stack(
        [lab["windows"].reshape(6, 2, -1).sum(-1).T[:, 1:] for lab in labs]
    )
    den = by_panel.sum(0) - by_panel
    if den.shape != (4, 2, 5) or not (den > 0).all():
        raise ValueError("Empty guard")
    return np.broadcast_to(den[:, :, None, None, :], (4, 2, 2, 2, 5)).reshape(4, 40)


@torch.no_grad()
def collect(root):
    assert r.source.sha(prev.DEST) == LOCK
    assert r.source.sha(r.DEST) == g.LOCK and r.source.sha(r.base.DEST) == g.DIRECT
    ref = json.loads(r.DEST.read_text())
    prior = json.loads(r.base.DEST.read_text())
    assert ref["files"][:4] == [r.source.sha(r.hidden.path(j)) for j in range(4)]
    bd = np.asarray(prior["beta"][1])[:, -12:, 2]
    br = np.asarray(ref["beta"])[:, 5, :54]
    assert r.source.sha(r.source.DEST) == r.hidden.LOCKS[0][0]
    with np.load(r.source.DEST) as z:
        study = Training(
            0, z, *r.hidden.weights(), torch.from_numpy(bd), torch.from_numpy(br)
        )
        labs, _ = r.pool.replay(0, root, r.source.ROOT, study)
    study.check(True)
    plain = pack(study.stats)
    coef = g.solve(unpack(plain))
    target = json.loads(prev.DEST.read_text())
    assert tuple(target["views"]) == r.VIEWS
    error = np.max(abs(coef - np.array(target["beta"])))
    assert error < 1e-9
    return {
        "registration": REG,
        "source": LOCK,
        "run": 5525,
        "views": r.VIEWS,
        "seen": study.seen,
        "axes": "excludedPanel view [environment schedule error window] packedGramAndRhs",
        "base": plain,
        "groups": pack(study.windowStats.reshape(4, 6, 40, D, D + 1)),
        "counts": counts(labs),
        "windows": target["windows"][1:],
        "error": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = collect(parser.parse_args().root)
    if DEST.exists():
        with np.load(DEST) as saved:
            assert set(saved.files) == set(doc)
            for k, v in doc.items():
                np.testing.assert_array_equal(saved[k], v)
    else:
        with DEST.open("xb") as f:
            np.savez_compressed(f, **doc)
    print(float(doc["error"]), flush=True)
    print(r.source.sha(DEST), flush=True)
