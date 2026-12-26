"""R5562–5569. Re-read the alternative cause record with a frozen Qwen block."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_causes as causes
import torch

memory = causes.m.memory
source = causes.source
REG = causes.REG
LOCK = "3bc363d81bca64324ed18c342984997693cd82e790220bef5cf34d8bb60b6985"


def path(j):
    if j not in range(8):
        raise ValueError("Unknown panel")
    return (
        source.ROOT / f"rtm-autoresearch-{5562 + j}-confirmation-alternative-hidden.npz"
    )


def pairs(table, old, opposite):
    idx, prior, actual = old
    # Keep each factual row and its original parameters even if D coincides.
    twin = table[:, prior].copy()
    twin[2] = actual
    inv, match, alternative = memory.compress(idx, twin, opposite)
    np.testing.assert_array_equal(match[inv], idx)
    factual = actual[match]
    restored = memory.revise(alternative, factual[:, 0, 4:7])
    np.testing.assert_array_equal(restored, factual)
    np.testing.assert_array_equal(
        memory.revise(factual, alternative[:, 0, 4:7]), alternative
    )
    return (inv, prior[match], alternative), match


def load(j):
    assert source.sha(causes.DEST) == LOCK
    assert (
        source.sha(causes.m.DEST)
        == "d552e90acf849520a922d0cee0171e3889dc03b294711484cdb20bc0764112b0"
    )
    refs = json.loads(causes.m.DEST.read_text())["files"]
    assert refs["cause-mix.npz"][j] == source.sha(causes.mix.path(j))
    assert refs["onset-hidden.npz"][j] == source.sha(memory.path(j))
    table, old = memory.load(j)
    with np.load(causes.DEST) as f:
        assert int(f["run"]) == 5561 and str(f["registration"]) == REG
        assert str(f[f"source{j}"]) == source.sha(causes.mix.path(j))
        assert int(f[f"prefixCount{j}"]) > 0
        assert f[f"errors{j}"].max() < 1e-10
        other, match = pairs(table, old, f[f"opposite{j}"])
    with np.load(memory.path(j)) as f:
        for x, y in zip(("index", "prior", "records"), old, strict=True):
            np.testing.assert_array_equal(f[x], y)
    return (table, other), match, old[2]


def panel(j, reader, net, locks, ws):
    actual_lock = source.sha(memory.path(j))
    data, match, actual = load(j)
    result = memory.panel(j, reader, net, locks, ws, inputs=data)
    probe = result["probe"]
    assert len(probe) == 8
    where = match[probe]
    restored = memory.revise(result["records"][probe], actual[where, 0, 4:7])
    assert torch.equal(memory.rotate(restored), memory.rotate(actual[where]))
    replay = memory.rotate(restored).reshape(-1, 2, 8)
    with np.load(memory.path(j)) as f:
        assert tuple(f["weights"]) == tuple(locks)
        target = f["reads"][:, :, where]
    scale = memory.hidden.scales(net)[1][0]
    errors = []
    for k, w in enumerate(ws):
        out = net.read(memory.pred.model.write(replay, w))[1].numpy()
        err = float(abs(out.reshape(target[:, k].shape) * scale - target[:, k]).max())
        assert err < 1e-8
        errors.append(err)
    assert source.sha(memory.path(j)) == actual_lock
    result.update(
        run=5562 + j,
        registration=REG,
        alternative=LOCK,
        factual=actual_lock,
        match=match,
        restoreError=errors,
    )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(8))
    args = p.parse_args()
    torch.set_num_threads(4)
    memory.run(args.model, args.indices, evaluate=panel, output=path)
