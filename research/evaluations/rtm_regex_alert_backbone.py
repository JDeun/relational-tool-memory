"""R5795 and R5797. Fit the alert policy, then read newly verified memory."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_regex_alert as task
import rtm_rounding_backbone as net
import torch

INPUT = "fa8ba17e0db31a63ad859b3479a801c1b5d7ac4ec70daffa0f2a4eb1febc7085"
HEADS = (0, 2)
FIELDS = ("coef", "trainCenter", "trainScale", "lossTrace")


def fit(features, prob, y, kind):
    """One cause against transient, restricted to the compatible training rows."""
    use = np.flatnonzero((y == kind) | (y == 1))
    order = np.r_[use, np.arange(len(y), len(features))]
    base = np.log(prob[order, kind]) - np.log(prob[order, 1])
    result = net.correct(
        features[order], base, (y[use] == kind).astype(float), np.zeros((2, 3))
    )
    p = np.column_stack([result["probabilities"], result["silent"], net.sigmoid(base)])[
        len(use) :
    ]
    if not ((p > 0) & (p < 1)).all():
        raise ArithmeticError("Expected finite conditional odds")
    return {**{k: result[k] for k in FIELDS}, "conditional": p.T}


def combine(heads):
    """Convert error:transient and persistent:transient probabilities to joint mass."""
    r = heads / (1 - heads)
    mass = np.stack([r[..., 0], np.ones_like(r[..., 0]), r[..., 1]], axis=-1)
    return mass / mass.sum(-1, keepdims=True)


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def read_states(reader, h, action=0, reply=None, *, encode=task.encode):
    s, p = encode(h, action, reply)
    z = net.writes(s)
    shared = net.extract(reader, z)
    return shared, p, z


def first(reader, v, *, read=read_states):
    rows = []
    for i, x in enumerate(v["history"]):
        h = np.concatenate((x, v["test"]))
        f, p, z = read(reader, h)
        rows.append(
            {"features": f, **stack([fit(f, p, v["labels"][i], j) for j in HEADS])}
        )
    r = stack(rows)
    r["belief"] = combine(np.moveaxis(r["conditional"], 1, -1))
    np.testing.assert_allclose(
        r["belief"][:, -1], np.stack([p[task.D :]] * len(rows)), atol=1e-12, rtol=0
    )
    r["actions"] = task.choose(r["belief"])
    return r, z[[0, 17, task.D - 1, task.D, task.D + 137, -101, -2, -1]]


def answered(reader, v, response, *, read=read_states):
    # All worlds give the same alert. Only one answer at a time can enter a write.
    if response.shape != (task.N, 3, 2) or not np.array_equal(
        response, np.broadcast_to(task.PAIRS, response.shape)
    ):
        raise ValueError("Unexpected native intervention table")
    rows = []
    restored = []
    changed = []
    traces = []
    checks = []
    for action, kind in ((2, 0), (1, 2)):
        # The middle world always leaves exactly two candidates.
        reply = response[:, 1, action - 1].copy()
        ledger = reply.copy()
        v1, p1, z1 = read(reader, v["test"], action, ledger)
        # Independently rewrite an opposite reply. It selects a singleton.
        ledger[:] = 1 - reply
        wrong, pbad, zbad = read(reader, v["test"], action, ledger)
        assert (pbad[:, 2 - kind] == 1).all()
        different = np.max(np.abs(v1[:, 0] - wrong[:, 0]), axis=-1) > 1e-12
        changed.append(int(different.sum()))
        if not different.all():
            raise ArithmeticError("Unresponsive hidden state")
        ledger[:] = response[:, 1, action - 1]
        assert (ledger == reply).all()
        back, pback, zback = read(reader, v["test"], action, ledger)
        traces.append(np.stack([v1[:, 0], wrong[:, 0], back[:, 0]]))
        np.testing.assert_array_equal(pback, p1)
        np.testing.assert_array_equal(zback, z1)
        gap = float(abs(back - v1).max())
        if gap > 1e-8:
            raise ArithmeticError("Restored states differ")
        restored.append(gap)
        checks.extend([z1[7], zbad[15], zback[-1], z1[-16]])
        group = []
        for i, x in enumerate(v["history"]):
            train, p, _ = read(reader, x, action, int(task.PAIRS[1, action - 1]))
            features = np.concatenate([train, v1])
            prior = np.concatenate([p, p1])
            result = fit(features, prior, v["labels"][i], kind)
            # No refit on restored rows. Test probabilities are deterministic
            # functions of the same base, features and saved coefficients.
            np.testing.assert_array_equal(v1, back)
            np.testing.assert_allclose(
                result["conditional"][-1], p1[:, kind], rtol=0, atol=1e-12
            )
            group.append({"features": features, **result})
        rows.append(stack(group))
    return {
        **{k: np.stack([r[k] for r in rows], axis=1) for k in rows[0]},
        "restored": np.array(restored),
        "trace": np.stack(traces),
        "changed": np.array(changed),
    }, np.stack(checks)


def run(name, model, data, out, responses=None):
    from rtm_carry_online_budget_confirmation_source_live import Live

    v = task.load(data, INPUT)
    post = responses is not None
    number = 5797 if post else 5795
    dest = out / f"rtm-autoresearch-{number}-regex-alert-{name}.json"
    out.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    meta = {
        "run": number,
        "registration": task.REG,
        "source": INPUT,
        "name": name,
        "arms": task.ARMS,
        "seeds": task.TRAIN,
        "axes": "conditional=development sample,head [error,persistent],arm,test history; features=sample,optional updated head,training then test row,feature kind,coordinate; belief=sample,arm,history,cause",
    }
    reader = Live(name, model, out)
    start = perf_counter()
    if post:
        from rtm_regex_alert_reply import LOCK

        response = task.load(responses, LOCK)
        meta["replies"] = LOCK
        rows, z = answered(reader, v, response["answers"])
        meta["changed"] = rows["changed"].tolist()
        meta["restored"] = rows["restored"].tolist()
    else:
        rows, z = first(reader, v)
        meta["counts"] = [
            [np.bincount(a, minlength=3).tolist() for a in group]
            for group in rows["actions"]
        ]
    meta["seconds"] = perf_counter() - start
    meta["audit"] = reader.finish(torch.from_numpy(z))
    assert meta["audit"]["hiddenBlockRows"] == 3 * (2 if post else 1) * len(
        task.TRAIN
    ) * (task.D + task.N)
    task.save(dest, meta, rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("qwen", "gemma"))
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--responses", type=Path)
    run(**vars(parser.parse_args()))
