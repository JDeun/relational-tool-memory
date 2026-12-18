"""R1952. Apply both frozen schedules to independent histories, without any labels."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_advantage_score as previous
import rtm_carry_delivery_timing_features as source
import torch

model = previous.model
policy = model.prior
base = model.base
threshold = previous.old.method
study = source.study
sha = source.sha
NAMES = previous.NAMES
PATH = source.PATH.with_name("rtm-autoresearch-1952-frozen.npz")
TIMES = PATH.with_name("rtm-autoresearch-1952-times.json")


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def params(adv):
    for path, lock in ((model.PATH, adv), (policy.PATH, model.REFERENCE)):
        assert sha(path) == lock
        with np.load(path, allow_pickle=False) as f:
            assert (
                tuple(f["names"]) == policy.KINDS
                and str(f["prompt"]) == model.policy.PROMPT
            )
            np.testing.assert_array_equal(f["ids"], model.policy.IDS)
            for k in policy.KINDS:
                yield k, torch.from_numpy(f[k + "_weights"])


def decide(x, scores, direct):
    assert sha(threshold.PATH) == previous.old.LOCK
    with np.load(threshold.PATH, allow_pickle=False) as raw:
        t = float(raw["threshold"])
    shared = threshold.choose(threshold.features(x.numpy()), t)
    ranks = policy.choose(x[None], torch.from_numpy(scores)).numpy()
    learned = np.concatenate([ranks[:6], shared[None], ranks[6:]])
    off = policy.choose(x, torch.zeros_like(x[..., 1, 5])).numpy()
    np.testing.assert_array_equal(off, direct[:, 0, 0])
    out = []
    for i, (rank, slot) in enumerate(direct):
        new = learned[:, i]
        location = slot[4 + new, source.run.IDS]
        when = np.vstack([new, rank])
        where = np.vstack([location, slot])
        assert (where <= when).all()
        for j in range(1, 9):
            code = np.where(when < j, 8 * when + where, -1)
            assert not np.ptp(code.reshape(len(when), -1, 2**j), axis=1).any()
        out.append(np.stack([when, where]))
    decisions = np.stack(out).astype(np.uint8)
    assert decisions.shape == (256, 2, len(NAMES) - 2, 256)
    return decisions


def forecast(base, p, i, decisions):
    return study.forecast(base, p, i, *decisions[i])


def digests(doc, decisions):
    baseline = hashlib.sha256()
    full = hashlib.sha256()
    b, p = source.replay(doc)
    for i in range(len(decisions)):
        pred = forecast(b, p, i, decisions)
        assert pred.shape == (27, 256, 64) and 0 <= pred.min() <= pred.max() <= 1
        baseline.update(pred[13:].astype("<f8", copy=False).tobytes())
        full.update(pred.astype("<f8", copy=False).tobytes())
    assert baseline.hexdigest() == str(doc["forecasts"])
    return full.hexdigest()


def prepare(path, lock, adv):
    assert sha(source.PATH) == lock
    doc = read(source.PATH)
    x = torch.from_numpy(doc["x"])
    assert x.shape == (256, 254, 2, 8)
    start = perf_counter()
    reader = policy.study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "read": {}}
    a = x.reshape(-1, 2, 8)
    scores = []
    audits = []
    for name, (kind, w) in zip(NAMES[:6] + NAMES[7:13], params(adv), strict=True):
        start = perf_counter()
        with torch.no_grad():
            s = torch.cat(
                [policy.read(reader, u, kind, w) for u in a.split(256)]
            ).reshape(256, 254)
        times["read"][name] = perf_counter() - start
        scores.append(s.numpy())
        if kind == "internal":
            checks = policy.audit(reader, a[::4064], w)
            audits.append(list(checks.values()))
        print(name, times["read"][name], flush=True)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(q.grad is None for q in reader.base.net.model.parameters())
    scores = np.stack(scores)
    decisions = decide(x, scores, doc["decisions"])
    full = digests(doc, decisions)
    return {
        "source": np.array(lock),
        "weights": np.array([adv, model.REFERENCE, previous.old.LOCK]),
        "names": np.array(NAMES),
        "scores": scores,
        "decisions": decisions,
        "forecasts": np.array(full),
        "checkNames": np.array(list(checks)),
        "checks": np.stack(audits),
        "ordinary": np.array([len(after), 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(base, "PROMPT", model.policy.PROMPT),
        patch.object(base, "WORDS", model.policy.WORDS),
        patch.object(base, "IDS", model.policy.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]), *sys.argv[2:])
    source.fresh.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["forecasts"], doc["checks"])
