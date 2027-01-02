"""R1982. Apply all R1967 policies using only the currently received prefix."""

import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_duration_features as source
import rtm_carry_delivery_duration_score as training
import rtm_carry_delivery_timing_frozen as old
import torch

duration = training.model
contrast = duration.prior
paired = contrast.paired
center = paired.center
policy = old.policy
base = old.base
sha = source.sha
read = old.read
forecast = old.forecast
NAMES = training.NAMES
PATH = source.PATH.with_name("rtm-autoresearch-1982-frozen.npz")
TIMES = PATH.with_name("rtm-autoresearch-1982-times.json")
WEIGHTS = {
    duration.PATH: "468ddaa9372111139f6fecec047df549d13129b06dc02ef26cee486fa8b1cd31",
    contrast.PATH: duration.REF,
    center.PATH: "274da8dca7f81ae07c02e78aabf169735d722ad6dec4cf0476e17a8c784529db",
    old.model.PATH: center.REF,
    policy.PATH: old.model.REFERENCE,
    center.training.PATH: center.LOCK,
    old.threshold.PATH: old.previous.old.LOCK,
}
SCORE_NAMES = NAMES[:12] + NAMES[19:31] + NAMES[32:38]


def verify_weights():
    for path, lock in WEIGHTS.items():
        assert sha(path) == lock
    assert NAMES[12:19] == paired.NAMES and NAMES[25:] == old.NAMES
    assert len(set(NAMES)) == 52 and len(SCORE_NAMES) == 30


def params():
    verify_weights()
    for path in list(WEIGHTS)[:5]:
        with np.load(path, allow_pickle=False) as f:
            assert (
                tuple(f["names"]) == policy.KINDS
                and str(f["prompt"]) == old.model.policy.PROMPT
            )
            np.testing.assert_array_equal(f["ids"], old.model.policy.IDS)
            for k in policy.KINDS:
                yield k, torch.from_numpy(f[k + "_weights"]), path == center.PATH


def decide(x, scores, direct):
    assert x.shape == (256, 254, 2, 8) and scores.shape == (30, 256, 254)
    prior = old.decide(x, scores[18:], direct)
    delta = paired.adjust(scores[18:24])
    new = np.concatenate(
        [
            contrast.choose(x[None], torch.from_numpy(scores[:12])),
            paired.choose(x, np.concatenate([delta, -delta[:1]])),
            policy.choose(x[None], torch.from_numpy(scores[12:18])).numpy(),
        ]
    )
    assert new.shape == (25, 256, 256)
    result = []
    for i, (_, slot) in enumerate(direct):
        rank = new[:, i]
        where = slot[4 + rank, source.run.IDS]
        assert (where <= rank).all()
        for j in range(1, 9):
            code = np.where(rank < j, rank * 8 + where, -1)
            assert not np.ptp(code.reshape(25, -1, 2**j), axis=1).any()
        result.append(np.stack([rank, where]))
    decisions = np.concatenate([np.stack(result).astype(np.uint8), prior], axis=2)
    assert decisions.shape == (256, 2, len(NAMES) - 2, 256)
    return decisions


def digests(doc, decisions):
    baseline = hashlib.sha256()
    full = hashlib.sha256()
    b, p = source.replay(doc)
    for i in range(len(decisions)):
        pred = forecast(b, p, i, decisions)
        assert (
            pred.shape == (len(NAMES), 256, 64) and 0 <= pred.min() <= pred.max() <= 1
        )
        baseline.update(pred[-14:].astype("<f8", copy=False).tobytes())
        full.update(pred.astype("<f8", copy=False).tobytes())
    assert baseline.hexdigest() == str(doc["forecasts"])
    return full.hexdigest()


def prepare(path, lock):
    assert sha(source.PATH) == lock
    verify_weights()
    doc = read(source.PATH)
    x = torch.from_numpy(doc["x"])
    assert x.shape == (256, 254, 2, 8)
    mean = torch.from_numpy(read(center.training.PATH)["mean"])
    t = perf_counter()
    reader = policy.study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - t, "read": {}}
    a = x.reshape(-1, 2, 8)
    scores = []
    audits = []
    for name, (kind, w, centered) in zip(SCORE_NAMES, params(), strict=True):
        assert name == kind or name.endswith("_" + kind)
        with torch.no_grad(), center.centered(mean) if centered else nullcontext():
            t = perf_counter()
            s = torch.cat(
                [policy.read(reader, u, kind, w) for u in a.split(256)]
            ).reshape(256, 254)
            times["read"][name] = perf_counter() - t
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
        "weights": np.array(list(WEIGHTS.values())),
        "names": np.array(NAMES),
        "readouts": np.array(SCORE_NAMES),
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
        patch.object(base, "PROMPT", old.model.policy.PROMPT),
        patch.object(base, "WORDS", old.model.policy.WORDS),
        patch.object(base, "IDS", old.model.policy.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]), sys.argv[2])
    source.fresh.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["forecasts"], doc["checks"])
