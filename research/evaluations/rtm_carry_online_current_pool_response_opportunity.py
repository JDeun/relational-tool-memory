"""R3044–3050. Separate earlier alarms from fourth-opportunity confirmations."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_return_weight as study
import torch

prev, extra, first = study.prev, study.extra, study.first
COLUMNS = (
    "base",
    "return",
    "constant",
    "firstThree",
    "fourth",
    "constantFirst",
    "constantFourth",
    "massFirst",
    "massFourth",
)


def sources(lock):
    docs = []
    for run in (
        "3043-return-weight",
        "3037-projection",
        "3030-nested",
        "3022-extra",
        "3015-centered",
    ):
        path = prev.ROOT / f"rtm-autoresearch-{run}.json"
        assert prev.fit.model.sha(path) == lock
        doc = json.loads(path.read_text())
        docs.append(doc)
        lock = doc["source"]
    src, ref = first.sources(lock)
    return docs[0], docs[1], docs[-1], src, ref


def outcomes(row, features, docs, n):
    source, project, parent, src, ref = docs
    key = str(n)
    cell = np.array(src["fits"][key]["cell"])
    w = np.array(ref["fits"][key]["weights"]["common"]["theta"])[0]
    initial = np.array(parent["fits"][key]["theta"])[extra.BASE]
    doc = project["fits"][key]
    c = source["fits"][key]["constant"]
    x, z, _, _, anchor, early = extra.stage(features, cell, w, initial)
    u = first.apply(
        x, study.proj.apply(z, doc["projection"]), anchor, early, np.array(doc["theta"])
    )
    original, b, *_ = row[0][1]
    late = original[:, :, :, extra.BASE : extra.BASE + 1]
    p = late + u * (b[:, None, :, None] - late)
    g = x[:, :, :, None, :, 15]
    return study.combine(p[:, :, :, -1:], p, g, c), early, late


def check_overlap(n, features, pred):
    d, stops, _, chosen, _ = prev.read.panels.archive.inputs(n)
    assert (stops[1] == 3).all() and (stops[0] >= 0).all() and (stops[0] <= 3).all()
    shared = stops[0] == 3
    assert shared.any() and not shared.all()
    h, p = np.indices(shared.shape)
    j = np.stack([chosen[h, p, t] for t in stops], axis=1)
    step = np.stack([d["steps"][h, t] for t in stops], axis=1)
    verified = np.stack([d["verified"][h, p, k] for k in j.transpose(1, 0, 2)], axis=1)
    x, z, early, *_ = features
    np.testing.assert_allclose(
        x[..., 0, 1] * 3, stops.transpose(1, 0, 2), atol=1e-14, rtol=0
    )
    for v in (j, step, verified, x, z, early, pred):
        np.testing.assert_array_equal(v[:, 0][shared], v[:, 1][shared])
    return stops.transpose(1, 0, 2), int(shared.sum())


def split(pred, stop):
    _, full, c, b = np.moveaxis(pred, -2, 0)
    first_three = stop[..., None, None] < 3
    return np.stack(
        [
            b,
            full,
            c,
            np.where(first_three, full, b),
            np.where(first_three, b, full),
            np.where(first_three, c, b),
            np.where(first_three, b, c),
        ],
        -2,
    )


def audit(pred, steps, flips):
    checks = []
    for t in range(2):
        v = pred[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    return checks


def evaluate(n, row, features, docs):
    pred, early, late = outcomes(row, features, docs, n)
    stops, count = check_overlap(n, features, pred)
    p = split(pred, stops)
    assert not np.where(early[:, :, :, None, None, :], 0, p - late[..., None, :]).any()
    _, b, y, masks, steps, flips = row[0][1]
    checks = audit(p, steps, flips)
    target = y[:, None, None, None, None, :]
    gain = (b[:, None, :, None, None, :] - target) ** 2 - (p - target) ** 2
    fourth = np.broadcast_to(stops[..., None, None] == 3, gain.shape[:-2] + (64,))
    vals = np.concatenate((gain, np.stack((~fourth, fourth), -2)), -2)
    scores = np.einsum("hspmkt,p->hsmkt", vals, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), {
        "shared": count,
        "checks": checks,
    }


def report(lock):
    docs = sources(lock)
    data, features = first.prior.materials()
    scores = []
    checks = {}
    for n, row, feature in zip(prev.TRIALS, data, features, strict=True):
        s, checks[n] = evaluate(n, row, feature, docs)
        scores.append(s)
    rows = {}
    for key, old, count, by, m in first.study.partial.aggregate(scores, docs[0]):
        previous = np.array(old["byTrial"])
        np.testing.assert_allclose(
            by[:, :, :3], previous[:, :, [3, 1, 2]], atol=1e-13, rtol=0
        )
        for j in (1, 2):
            np.testing.assert_allclose(
                by[:, :, 2 * j + 1] + by[:, :, 2 * j + 2],
                by[:, :, 0] + by[:, :, j],
                atol=1e-13,
                rtol=0,
            )
        np.testing.assert_allclose(by[:, :, 7:].sum(-1), 1, atol=1e-14, rtol=0)
        if "/fourth/" in key:
            np.testing.assert_array_equal(by[:, :, 4], by[:, :, 1])
            np.testing.assert_array_equal(by[:, :, 3], by[:, :, 0])
            assert not by[:, :, 7].any()
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(extra.NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3050,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": extra.NAMES,
        "checks": checks,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
