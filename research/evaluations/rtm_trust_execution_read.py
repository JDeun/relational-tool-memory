"""R1301. Freeze direct reads from paired training-execution evidence."""

import sys
from time import perf_counter

import numpy as np
import rtm_trust_execution_pairs as pairs
import rtm_trust_library_joint as joint
import torch

b, digest = pairs.b, pairs.digest
LOCK = "8aef8baabbf022b73b01a4388f89a235ad09d2ef70be177188302f79eb911a05"
PATH = pairs.lib.score.root / "rtm-autoresearch-1301-execution.json.gz"
PRIMARY = "exec_AB_linked_joint"


def predict(args, tables):
    a, _, rows, ledger, h = args
    result = {}
    for mode in ("A", "B", "AB"):
        for k in ("linked", "strong"):
            T = np.asarray(tables[mode][k])
            prefix = f"exec_{mode}_{k}_"
            result[prefix + "initial"] = joint.age.filter_age(
                a, a @ T, rows, ledger, 0.01, h
            )[0]
            for full in (True, False):
                label = "joint" if full else "start"
                result[prefix + label] = joint.infer(a, T, rows, ledger, h, full)
    pooled = np.asarray(tables["B"]["pooled"])[0]
    result["exec_pooled"] = joint.age.filter_age(a, pooled, rows, ledger, 0.01, h)[0]
    assert len(result) == 19
    preds = {}
    for k, v in result.items():
        np.testing.assert_allclose(v[0], result[PRIMARY][0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(v.sum((1, 2)), 1, rtol=0, atol=1e-10)
        preds[k] = v[..., 1].sum(-1).clip(0, 1).tolist()
    return preds


def prepare():
    doc = b.fresh.read(pairs.PATH)
    assert digest(doc) == LOCK
    out = {}
    elapsed = 0.0
    for i, (_, args) in enumerate(pairs.lib.replay.cases(range(20))):
        begin = perf_counter()
        pred = predict(args, doc["tables"])
        elapsed += perf_counter() - begin
        for k, v in pred.items():
            out.setdefault(k, []).append(v)
        if (i + 1) % 32 == 0:
            print(i + 1, elapsed, file=sys.stderr, flush=True)
    assert all(np.shape(v) == (192, 64) for v in out.values())
    return {"run": 1301, "source": LOCK, "forecasts": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, data)
    assert b.fresh.read(PATH) == data
    print(digest(data))
