"""R4853. Verify sequential isolation of Qwen after real writes and a failed read."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import qwen35_checkpoint as checkpoint
import rtm_carry_online_budget_evidence_fit as fit
import rtm_trust_local_qwen as qwen
import torch
from torch.nn import functional as F

REGISTER = "10ba61e507837ee059933f1c433c8b07d8e7fa2b"
TRIAL = fit.ROOT / "rtm-autoresearch-4812-evidence-score.json"
LOCK = "2d96aa2ce7604095dfa682712b8432cde0cd9d5ab31355881be8a4037ccc48e3"
PUBLIC = fit.ROOT / "rtm-autoresearch-671-cross-backbone.json"
FIXED = "8777ec74287ac79d7eeed7333d7ba2f820d3dbbab52c4f1bd2740ff6a59626f4"
model = fit.train.model
sha = model.sha


def emit(row):
    print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


def fixtures(path):
    assert sha(TRIAL) == LOCK and sha(PUBLIC) == FIXED
    assert sha(path) == json.loads(PUBLIC.read_text())["fixtureSha256"]
    suites = json.loads(path.read_text())["public"]
    assert len(suites) == 6 and sorted(map(len, suites.values())) == [64] * 4 + [
        128,
        228,
    ]
    return [(k, j, r) for k, rows in suites.items() for j, r in enumerate(rows)]


def writes():
    ref = json.loads(TRIAL.read_text())["weights"]
    _, tables, hashes = fit.material()
    weights = []
    for seed in fit.train.SEEDS:
        both, replay = (fit.path(seed, k) for k in ("both", "replay"))
        for f in (both, replay):
            assert sha(f) == ref[f.name]
        with np.load(both) as b, np.load(replay) as r:
            np.testing.assert_array_equal(hashes, r["inputs"])
            scores = np.stack(
                [b["scores"][0], r["zero_scores"][0], r["reverse_scores"][0]]
            )
            weights.append(
                (torch.from_numpy(b["w_internal"]), torch.from_numpy(scores))
            )
    return torch.from_numpy(tables.reshape(3, -1, 2, 8)), weights


class InterruptedRead(Exception):
    pass


@torch.no_grad()
def exercise(reader, tables, weights, group, fail):
    net = reader.base.net
    text = net.model.model.language_model
    layer, norm, head, soft = text.layers[-1], text.norm, net.head, F.softmax
    attention = reader.base.attn
    hooks = tuple(attention._forward_pre_hooks)
    w, scores = weights[group % len(weights)]
    # Use the same two stored rows before, during and after the controls.
    idx = [(group * 137 + j) % tables.shape[1] for j in (1, 41)]
    z = model.write(tables[:, idx].reshape(-1, 2, 8), w)
    corners = model.net.corners(z)

    def restored():
        assert text.layers[-1] is layer and text.norm is norm and net.head is head
        assert reader.base.last.copies == 1 and F.softmax is soft
        assert tuple(attention._forward_pre_hooks) == hooks

    if fail:

        def interrupt(_module, _args):
            assert text.layers[-1] is reader.base.last and F.softmax is not soft
            raise InterruptedRead

        try:
            with attention.q_proj.register_forward_pre_hook(interrupt):
                reader.full(corners)
        except InterruptedRead:
            restored()
        else:
            raise AssertionError("fault injection did not run")
    raw = reader.full(corners)
    restored()
    out = model.net.joint(raw)[:, fit.train.dual.SLOTS] / reader.scale[False]
    err = float((out - scores[:, idx].reshape(-1, 2)).abs().max())
    assert err < 1e-8
    restore = model.write(tables[0, idx], w)
    repeated = reader.full(model.net.corners(torch.cat([restore, z[2:]])))
    restored()
    assert torch.equal(raw, repeated)
    return {
        "seed": fit.train.SEEDS[group % len(weights)],
        "error": err,
        "failedReadChecked": fail,
        "rows": idx,
        "zeroEffect": float((out[:2] - out[2:4]).abs().max()),
        "reverseEffect": float((out[:2] - out[4:6]).abs().max()),
    }


def ordinary(net, case, choices):
    name, j, row = case
    y = net.logits(row["prompt"])
    assert y.shape == (1, 248320) and y.isfinite().all()
    values = y[0, choices]
    return {
        "suite": name,
        "index": j,
        "sha": hashlib.sha256(y.contiguous().numpy().tobytes()).hexdigest(),
        "choices": values.tolist(),
        "correct": int(values.argmax()) == int(row["label"]),
    }


def run(path, fixture, smoke):
    cases = fixtures(fixture)
    tables, weights = writes()
    if smoke:
        cases = cases[:1]
    net = qwen.Frozen(path)
    keys = [
        net.tokenizer("Answer: " + s, add_special_tokens=False).input_ids
        for s in "ABCD"
    ]
    assert len({tuple(k[:-1]) for k in keys}) == 1
    choices = [k[-1] for k in keys]
    assert len(set(choices)) == 4
    emit(
        {
            "run": 4853,
            "registration": REGISTER,
            "smoke": smoke,
            "source": LOCK,
            "fixture": sha(fixture),
            "model": checkpoint.MODEL,
            "revision": checkpoint.REVISION,
            "choices": choices,
            "cases": len(cases),
        }
    )
    baseline = []
    for case in cases:
        row = ordinary(net, case, choices)
        baseline.append(row)
        emit({"before": row})
    with patch.object(qwen, "Frozen", return_value=net):
        reader = model.net.Reader(path)
    assert reader.base.net is net
    for i, case in enumerate(cases):
        if i % 12 == 0:
            emit({"read": exercise(reader, tables, weights, i // 12, i == 0)})
        row = ordinary(net, case, choices)
        emit({"after": row})
        assert row == baseline[i]
    assert all(v.grad is None for v in net.model.parameters())
    emit({"verified": len(cases)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.path, args.fixtures, args.smoke)
