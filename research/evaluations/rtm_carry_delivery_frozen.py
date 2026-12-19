"""R1928. Freeze the ten previously trained selectors on new observation prefixes."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_expected_score as old
import rtm_carry_delivery_fresh as fresh
import torch

expected = old.run
policy = expected.prior
base = policy.base
study = policy.study
LOCK = "cb22e7212e45fdc4aa23960827bfee333a51964ac0ebaf161c61310b9e227d67"
PATH = fresh.BASE.with_name("rtm-autoresearch-1928-frozen.npz")
TIMES = PATH.with_name("rtm-autoresearch-1928-times.json")


def parameters():
    for source, lock in ((expected.PATH, LOCK), (policy.PATH, expected.LOCK)):
        assert fresh.sha(source) == lock
        with np.load(source, allow_pickle=False) as raw:
            assert (
                tuple(raw["names"]) == study.KINDS
                and str(raw["prompt"]) == policy.PROMPT
            )
            np.testing.assert_array_equal(raw["ids"], policy.IDS)
            for kind, w in zip(study.KINDS, raw["weights"], strict=True):
                yield kind, torch.from_numpy(w)


def prepare(path, lock):
    assert fresh.sha(fresh.REVIEW) == lock
    with np.load(fresh.REVIEW, allow_pickle=False) as f:
        x = torch.from_numpy(f["x"])
        off = policy.choose(x, torch.zeros_like(x[..., 1, 6])).numpy()
        np.testing.assert_array_equal(off, f["choice"][0])
    start = perf_counter()
    reader = study.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start, "read": {}}
    a = x.reshape(-1, 2, 8)
    choices, scores, audits = [], [], []
    for name, (k, w) in zip(old.EXTRA, parameters(), strict=True):
        start = perf_counter()
        with torch.no_grad():
            s = torch.cat(
                [reader.score(study.write(u, w), k)[:, 0] for u in a.split(256)]
            ).reshape(256, 16, 4)
            sel = policy.choose(x, s)
        times["read"][name] = perf_counter() - start
        scores.append(s.numpy())
        choices.append(sel.numpy())
        if k == "internal":
            checks = policy.audit(reader, x.reshape(-1, 4, 2, 8)[::1024], w)
            audits.append(list(checks.values()))
        print(name, times["read"][name], flush=True)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(q.grad is None for q in reader.base.net.model.parameters())
    return {
        "source": np.array(lock),
        "weights": np.array([LOCK, expected.LOCK]),
        "names": np.array(old.EXTRA),
        "scores": np.stack(scores),
        "choice": np.stack(choices),
        "off": off,
        "checkNames": np.array(list(checks)),
        "checks": np.array(audits),
        "ordinary": np.array([len(after), 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(base, "PROMPT", policy.PROMPT),
        patch.object(base, "WORDS", policy.WORDS),
        patch.object(base, "IDS", policy.IDS),
    ):
        doc, times = prepare(Path(sys.argv[1]), sys.argv[2])
    fresh.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
