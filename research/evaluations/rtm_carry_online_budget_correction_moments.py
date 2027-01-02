"""R4956–4959. Sufficient statistics from the disclosed R4540 panels only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_correction_only as trial
import torch

REG = "578d0e1ca0db77cc3d6861165b0b449cb37954b9"
LOCK = "aee8b6996365b6c46490d67c8dbea0725b8984a5b964d8263c076774ddfdf5b1"
old = trial.old
ROOT = trial.f.ROOT
ARMS = old.ARMS
INDEX = (7, 6, 14, 11, 1, 4, 5, 2, 3, 0)
METHODS = tuple(trial.MODES[i] for i in INDEX)


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4956 + i}-mixture.npz"


def blocks(doc, t, prob, y, masks):
    one = doc["one"][t]
    w = doc["prob"][t]
    k, paths, m = one.shape
    assert (k, paths, m) == (256, 9, 64)
    assert np.isin(y, (0, 1)).all() and w.min() >= 0
    conds = []
    for j, env in enumerate(old.ENVS):
        for phase, mask in masks.items():
            valid = mask & ((np.arange(k) // 128 == j)[:, None])
            assert valid.any()
            conds.append((f"{env}/{old.forecast.SCHEDULES[t]}/{phase}", valid))
    stats = np.zeros((len(conds), 3, 10, 10))
    error = 0.0
    test = np.arange(1, 11) / 55
    residual = y[:, None] - one
    for step in trial.changes(doc, t, prob):
        # Retain only nonzero weighted updates. The denominator includes all requests.
        active = (w[..., None] > 0) & np.any(step[:, INDEX] != 0, axis=(0, 1))
        h, p, r = np.where(active)
        weights = w[h, p]
        e = residual[h, p, r]
        x = step[:, :, h, p, r][:, INDEX, :]
        assert x.shape == (3, 10, len(h)) and not x[:, 0].any()
        for j, (_, mask) in enumerate(conds):
            q = weights * mask[h, r] / mask.sum()
            b = (x * (q * e)).sum(-1)
            g = b[:, :, None] + b[:, None, :] - (x * q) @ x.transpose(0, 2, 1)
            g = (g + g.transpose(0, 2, 1)) / 2
            stats[j] += g / 5
            direct = np.einsum("i,aik->ak", test, x)
            check = ((e**2 - (e - direct) ** 2) * q).sum(-1)
            error = max(error, float(abs(test @ g @ test - check).max()))
    return {k: v for (k, _), v in zip(conds, stats, strict=True)}, error


def create(folder):
    src = ROOT / "rtm-autoresearch-4940-archive-comparisons.json"
    assert trial.seal.sha(src) == LOCK
    ref = json.loads(src.read_text())
    assert ref["secondaryMethods"] == list(trial.MODES) and ref["candidates"] == list(
        ARMS
    )
    items, key, docs = old.trial.seal.load()
    head, files, labels = old.trial.outcomes(items, key)
    assert old.value.pred.sha(old.value.TRIAL) == old.value.LOCK
    origin = json.loads(old.value.TRIAL.read_text())
    assert key == origin["seal"] and head == origin["publication"]
    assert {str(k): v for k, v in files.items()} == origin["sources"]
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        prob, _ = old.inputs(i, doc)
        rows = {}
        errors = []
        for t in range(2):
            partial, err = blocks(doc, t, prob[t], y, masks)
            errors.append(err)
            rows.update(partial)
        assert len(rows) == 24
        for k, g in rows.items():
            diag = np.diagonal(g, axis1=1, axis2=2)
            expected = np.asarray(ref["secondary"]["panels"][i]["rows"][k]["means"])[
                :, INDEX
            ]
            errors.append(float(abs(diag - expected).max()))
        dest = path(i, folder)
        assert not dest.exists() and max(errors) < 1e-14
        np.savez_compressed(
            dest,
            run=4956 + i,
            registration=REG,
            source=LOCK,
            panels=np.asarray(sorted(rows)),
            methods=METHODS,
            arms=ARMS,
            gains=np.stack([rows[k] for k in sorted(rows)]),
            error=max(errors),
        )
        print(i, trial.seal.sha(dest), max(errors), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    torch.set_num_threads(1)
    create(args.folder)
