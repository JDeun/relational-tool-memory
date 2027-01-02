"""R4969–4972. Learn the reliance on slow and fast corrections, keeping the prior fixed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_duration_score as protocol
import torch

REG = "745b60b9490a5d7eb5dbb267f484a8e2ec116ac2"
ROOT = protocol.duration.old.ROOT
old = protocol.gate.old
METHODS = (
    "internal",
    "direct",
    "relationOff",
    "linearized",
    "mlp",
    "untied",
    "probability",
    "corrected",
)
ACTIONS = ("first", "usual", "fast")
# Each row selects one of three updates at each end of the scalar read.
VERTEX = np.array(
    [[i == 1, i == 2, j == 1, j == 2] for i in range(3) for j in range(3)], float
)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4969 + i}-clock-head.npz"


def evidence(doc, t, reply):
    steps = doc["steps"]
    due = steps[:, 5] + 2
    late = steps[:, 6]
    k = np.arange(64)
    live = k >= due[:, None, None]
    refresh = (late > due)[:, None, None] & (k >= late[:, None, None])
    corrected = ((doc["flips"] & 32) != 0)[..., None]
    held = np.where(refresh, late[:, None, None], due[:, None, None])
    clock = np.broadcast_to(held, reply.shape)
    p = np.take_along_axis(np.where(corrected, reply, 1 - reply), clock, axis=-1)
    first, last = doc["indices"][:, t]
    index = np.where(refresh, last[..., None], first[..., None])
    # All decisions before arrival retain the first prediction.
    signals = np.tanh(doc["signals"]).mean(-1)
    assert signals.shape[:3] == (3, 5, 6) and not signals[:, :, 2].any()
    y = np.where(live, 2 * p - 1, 0.0)
    verified = np.where(live, 2.0 * corrected - 1, 0.0)
    audit = protocol.duration.factor.panel.prefix.audit
    # Independent forward walk only observes the response and reads once available.
    cur = np.zeros_like(first)
    val = np.zeros_like(first, dtype=float)
    for j in range(64):
        new = due == j
        reread = (late > due) & (late == j)
        cur[new] = first[new]
        cur[reread] = last[reread]
        update = new | reread
        same = corrected[update, :, 0]
        now = reply[update, :, j]
        val[update] = 2 * np.where(same, now, 1 - now) - 1
        np.testing.assert_array_equal(val, y[..., j])
        np.testing.assert_array_equal(cur, np.where(live[..., j], index[..., j], 0))
    pair = np.stack([y, verified])
    check = 0.0
    for seed in range(5):
        # Gather only the scalar scores, avoiding any model change or new reads.
        z = signals[:, seed][:, :, index]
        z = np.where(live, z, 0.0)
        extra = np.broadcast_to(pair, (3, *pair.shape))
        raw = np.concatenate((z, extra), axis=1)
        assert abs(raw).max() <= 1 + 1e-12
        count, error = audit(
            np.moveaxis(raw.reshape(24, 256, 9, 64), 0, -1), steps, doc["flips"]
        )
        assert count > 0 and error < 1e-8
        check = max(check, error)
        yield raw, check


def moment(delta, resid, z, q):
    # delta: two changes, z: [arm, method, request], q: slice weights
    minus = (1 - z) * 0.5
    plus = (1 + z) * 0.5
    cols = np.concatenate(
        [minus[..., None, :] * delta, plus[..., None, :] * delta], axis=-2
    )
    b = cols @ (q * resid).T
    gram = np.stack([(cols * w) @ cols.swapaxes(-1, -2) for w in q], axis=-3)
    b = b.swapaxes(-1, -2) @ VERTEX.T
    matrix = b[..., None, :] + b[..., :, None] - VERTEX @ gram @ VERTEX.T
    g = (matrix + matrix.swapaxes(-2, -1)) * 0.5
    w = np.arange(1, 10) / 45
    # Independently build a mixture from two categorical distributions.
    table = w.reshape(3, 3)
    u = table.sum(1)[1:] @ delta
    v = table.sum(0)[1:] @ delta
    move = minus * u + plus * v
    actual = (resid**2 - (resid - move) ** 2) @ q.T
    error = float(abs(w @ g @ w - actual).max())
    assert error < 1e-14
    return g, error


def collect(i, doc, y, masks, check, folder):
    dest = path(i, folder)
    assert not dest.exists()
    source = protocol.duration.path(i)
    assert sha(source) == check["hash"] and check["run"] == 4964 + i
    with np.load(source) as data:
        assert str(data["registration"]) == protocol.duration.REG
        values = data["values"]
    reply, _ = old.inputs(i, doc)
    entries = {}
    errors = []
    prefixes = []
    for t, sched in enumerate(old.forecast.SCHEDULES):
        p = doc["one"][t]
        w = doc["prob"][t]
        time = np.arange(64)
        live = time >= (doc["steps"][:, 5] + 2)[:, None, None]
        base, fast = values[:, :, t]
        np.testing.assert_allclose(np.where(live, p, 0), base[0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            np.where(live, doc["two"][t], 0), base[1], atol=1e-10, rtol=0
        )
        delta = np.stack(
            [
                np.where(live, doc["two"][t] - p, 0.0),
                np.clip(p + (fast[1] - fast[0]), 0, 1) - p,
            ]
        )
        assert not np.where(live, 0, delta).any()
        count, error = protocol.duration.factor.panel.prefix.audit(
            np.moveaxis(delta, 0, -1), doc["steps"], doc["flips"]
        )
        assert count > 0 and error < 1e-10
        prefixes.append(error)
        cases = []
        for j, env in enumerate(old.ENVS):
            for phase, mask in masks.items():
                valid = mask & ((np.arange(256) // 128 == j)[:, None])
                assert valid.sum() > 0
                cases.append((f"{env}/{sched}/{phase}", valid))
        h, a, k = np.where((w[..., None] > 0) & (delta != 0).any(0))
        weights = np.stack([w[h, a] * mask[h, k] / mask.sum() for _, mask in cases])
        err = y[h, k] - p[h, a, k]
        total = np.zeros((3, len(METHODS), 12, 9, 9))
        for z, ce in evidence(doc, t, reply[t]):
            gain, err1 = moment(delta[:, h, a, k], err, z[:, :, h, a, k], weights)
            total += gain / 5
            errors.append(err1)
            prefixes.append(ce)
        for k, (name, _) in enumerate(cases):
            entries[name] = total[:, :, k]
    assert len(entries) == 24
    g = np.stack([entries[k] for k in sorted(entries)])
    assert g.shape == (24, 3, 8, 9, 9) and np.isfinite(g).all()
    assert not g[..., 0, 0].any()
    assert np.allclose(g[:, 0, 2], g[:, 2, 2], atol=1e-14, rtol=0)
    np.savez_compressed(
        dest,
        run=4969 + i,
        registration=REG,
        source=check["hash"],
        arms=old.ARMS,
        actions=ACTIONS,
        methods=METHODS,
        keys=sorted(entries),
        gains=g,
        error=max(errors),
        prefix=max(prefixes),
    )
    print(i, sha(dest), max(errors), max(prefixes), flush=True)


def prepare(folder):
    verify = ROOT / "rtm-autoresearch-4968-duration-checks.json"
    assert (
        sha(verify)
        == "bebb0fc1a5605e88cc63268e9ef9518f56f6e2f79efea87706fe912920d6157e"
    )
    checks = json.loads(verify.read_text())
    assert len(checks["data"]) == 4 and checks["examples"] == 49
    items, key, docs = old.trial.seal.load()
    head, files, labels = old.trial.outcomes(items, key)
    assert sha(old.value.TRIAL) == old.value.LOCK
    ref = json.loads(old.value.TRIAL.read_text())
    assert (
        head == ref["publication"]
        and key == ref["seal"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    for i, (doc, label, check) in enumerate(
        zip(docs, labels, checks["data"], strict=True)
    ):
        collect(i, doc, *label, check, folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    prepare(p.parse_args().folder)
