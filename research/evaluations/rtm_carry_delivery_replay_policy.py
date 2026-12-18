"""R2003. Cross the temporary action with the teacher, keeping observations fixed."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_replay_data as source
import torch

prior = source.prev
data = source.data
base = prior.base
prompt = prior.prompt
sha = data.sha
LOCK = "8a80f706f1c8fd5c9c4a316c3664ce96d5fdd7f22290bedb28c67f91512035d5"
BASELINE = "906fca10d7190f6f62e9b0a311f85207230faec6324d550265f72795e9c79230"
KINDS = prior.KINDS
ARMS = ("withdraw_y", "withdraw_soft", "replay_y", "replay_soft")


def output(arm, tag="npz"):
    assert arm in ARMS[1:] and tag in ("npz", "json")
    return source.PATH.with_name(f"rtm-autoresearch-2003-{arm}.{tag}")


def inputs(arm):
    assert arm in ARMS
    assert (
        sha(data.PATH) == prior.LOCK
        and sha(source.PATH) == LOCK
        and sha(prior.PATH) == BASELINE
    )
    path = source.PATH if arm.startswith("replay") else data.PATH
    with (
        np.load(source.PATH, allow_pickle=False) as t,
        np.load(path, allow_pickle=False) as f,
        np.load(prior.PATH, allow_pickle=False) as old,
    ):
        assert str(t["source"]) == prior.LOCK and str(old["source"]) == prior.LOCK
        assert tuple(old["names"]) == KINDS
        schedule = torch.from_numpy(old["schedule"])
        torch.testing.assert_close(
            schedule,
            torch.randperm(128, generator=torch.Generator().manual_seed(199701)),
        )
        x, p, w, test, q = (
            torch.from_numpy(f[k])
            for k in ("x", "prob", "weight", "test_x", "test_prob")
        )
        y = torch.from_numpy(t["teacher"] if arm.endswith("soft") else f["y"])
        np.testing.assert_array_equal(f["weight"], data.WEIGHT)
        np.testing.assert_array_equal(f["paths"], data.sample(128, 199601))
        np.testing.assert_array_equal(f["test_paths"], data.sample(384, 199602))
        assert y.shape == (128, 64) and y.min() >= 0 and y.max() <= 1
    return x, p, y, w, test, q, schedule


def check(doc, arm, q):
    assert str(doc["arm"]) == arm and str(doc["source"]) == LOCK
    assert str(doc["prior"]) == BASELINE and tuple(doc["names"]) == KINDS
    assert str(doc["prompt"]) == prompt.PROMPT and list(doc["ids"]) == prompt.IDS
    assert doc["checks"].shape == (6,) and abs(doc["checks"]).max() < 1e-8
    np.testing.assert_array_equal(doc["ordinary"], [6, 0])
    s = torch.from_numpy(doc["scores"])
    assert s.shape == (6, 384, 9, 64, 2) and s.isfinite().all()
    assert doc["loss"].shape == (6, 128) and np.isfinite(doc["loss"]).all()
    np.testing.assert_array_equal(prior.choose(q, s).numpy(), doc["choice"])
    with np.load(prior.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(doc["schedule"], f["schedule"])
        np.testing.assert_array_equal(doc["checkNames"], f["checkNames"])
    for k in KINDS:
        a = doc[k + "_weights"]
        assert a.shape == prior.policy.initial(k).shape and np.isfinite(a).all()


def train(reader, arm):
    x, p, y, w, test, q, schedule = inputs(arm)
    active = q[..., 1:] != q[..., :1]
    rows = test[active]
    doc = {
        "arm": np.array(arm),
        "names": np.array(KINDS),
        "source": np.array(LOCK),
        "prior": np.array(BASELINE),
        "schedule": schedule.numpy(),
        "prompt": np.array(prompt.PROMPT),
        "ids": np.array(prompt.IDS),
    }
    before = reader.base.net.ordinary()
    scores, choices, losses = [], [], []
    times = {}
    for k in KINDS:
        t = perf_counter()
        params, loss = prior.fit(reader, k, x, p, y, w, schedule)
        elapsed = perf_counter() - t
        print(arm, k, "train", elapsed, flush=True)
        t = perf_counter()
        with torch.no_grad():
            s = torch.zeros_like(q[..., 1:])
            s[active] = torch.cat(
                [prior.policy.read(reader, a, k, params) for a in rows.split(256)]
            )
            act = prior.choose(q, s)
        times[k] = [elapsed, perf_counter() - t]
        print(arm, k, "read", times[k][1], "changed", int((act != 0).sum()), flush=True)
        if k == "internal":
            audit = prior.audit(reader, rows[:: max(len(rows) // 16, 1)][:16], params)
        doc[k + "_weights"] = params.numpy()
        scores.append(s.numpy())
        choices.append(act.numpy().astype(np.uint8))
        losses.append(loss)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    assert all(a.grad is None for a in reader.base.net.model.parameters())
    doc.update(
        scores=np.stack(scores),
        choice=np.stack(choices),
        loss=np.stack(losses),
        ordinary=np.array([len(after), 0]),
        checkNames=np.array(list(audit)),
        checks=np.array(list(audit.values())),
    )
    check(doc, arm, q)
    return doc, times


def run(path):
    reader = prior.study.net.Reader(path)
    for arm in ARMS[1:]:
        dest = output(arm)
        times_path = output(arm, "json")
        if dest.exists() and times_path.exists():
            with np.load(dest, allow_pickle=False) as f:
                check(f, arm, inputs(arm)[5])
            print("verified", arm, sha(dest), flush=True)
            continue
        doc, times = train(reader, arm)
        data.data.save(dest, doc)
        if not times_path.exists():
            with times_path.open("x") as f:
                json.dump(times, f, sort_keys=True, allow_nan=False)
        print(arm, doc["checks"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(base, "PROMPT", prompt.PROMPT),
        patch.object(base, "WORDS", prompt.WORDS),
        patch.object(base, "IDS", prompt.IDS),
    ):
        run(Path(sys.argv[1]))
