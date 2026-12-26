"""R5317. Inject confidence into the actual final attention of frozen Qwen."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_binding_transfer as transfer
import rtm_carry_online_budget_paired_anchor as anchor
import torch
from qwen35_checkpoint import FILES, REVISION

from research.runtime.rtm_attention_strength import confidence, modulate

REG = "a3f30188be956e264bc496741e1177e715ae781f"
pred = transfer.pred
SLOTS = pred.dual.SLOTS
METHODS = ("tail", "full", "restore", "off", "direct", "bilinear")


def load_weights():
    keys = pred.locks()[1]
    out = []
    for k, seed in enumerate(pred.dual.train.SEEDS):
        path = pred.MODELS[1].output(seed)
        assert pred.sha(path) == keys[k]
        with np.load(path) as d:
            out.append(
                tuple(
                    torch.from_numpy(d["w_" + mode]) for mode in ("internal", "direct")
                )
            )
    return out, keys


@torch.no_grad()
def check(reader, x, w, ref):
    s = confidence(x)
    z = pred.model.write(x, w[0])
    v = modulate(z, s)
    corners = pred.model.net.corners(v)
    raw = reader.full(corners)
    full = pred.model.net.joint(raw)[:, SLOTS] / reader.scale[False]

    def read(writes, mode):
        return reader.score(writes, mode)[:, SLOTS]

    direct = pred.model.write(x, w[1])
    errors = [
        raw - reader.logits(corners),
        full - read(v, "internal"),
        read(modulate(z, torch.ones_like(s)), "internal") - ref,
        read(modulate(z, torch.zeros_like(s)), "internal"),
        read(modulate(direct, s), "direct") - s[:, None] * read(direct, "direct"),
        read(v, "mixed") - s[:, None] * read(z, "mixed"),
    ]
    result = np.array([float(err.abs().max()) for err in errors])
    assert np.isfinite(result).all() and result.max() < 1e-8, result
    return result


@torch.no_grad()
def panel(reader, i, ar, weights):
    old = transfer.validate_qwen(i, ar)
    x = torch.from_numpy(ar[f"writes{i}"])
    sel = torch.linspace(0, x.shape[1] - 1, 4).long()
    probe = x[:, sel].flatten(0, 1)
    flat = x.flatten(0, 1)
    s = confidence(flat).reshape(*x.shape[:2])
    torch.testing.assert_close(s, s[0].expand_as(s), atol=0, rtol=0)
    outputs = []
    audits = []
    for k, w in enumerate(weights):
        ref = torch.from_numpy(old[:, 1, k, 0])[:, sel].reshape(-1, 2)
        audits.append(check(reader, probe, w, ref))
        parts = []
        for part in flat.split(256):
            v = modulate(pred.model.write(part, w[0]), confidence(part))
            parts.append(reader.score(v, "internal")[:, SLOTS])
        score = torch.cat(parts).reshape(*s.shape, 2)
        assert torch.isfinite(score).all()
        outputs.append(score.numpy())
        print("panel", i, "seed", k, flush=True)
    internal = np.stack(outputs, axis=1)
    external = old[:, 1, :, 0] * s.numpy()[:, None, :, None]
    diff = abs(internal - external).max(-1)
    return {
        f"inside{i}": internal,
        f"strength{i}": s.numpy(),
        f"audit{i}": np.stack(audits),
        f"gap{i}": np.array([diff.max(), diff.mean(), (diff > 1e-8).sum(), diff.size]),
    }


def source():
    assert pred.sha(anchor.BASE) == anchor.LOCK
    src = json.loads(anchor.BASE.read_text())["reads"][1]
    assert pred.sha(transfer.QWEN) == src
    return src


def run(path, target):
    src = source()
    weights, locks = load_weights()
    reader = pred.model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    data = {
        "registration": np.array(REG),
        "source": np.array(src),
        "weights": locks,
        "revision": np.array(REVISION),
        "checkpoint": np.array(list(FILES.values())),
        "checks": np.array(METHODS),
    }
    with np.load(transfer.QWEN) as ar:
        for i in range(4):
            data.update(panel(reader, i, ar, weights))
    after = reader.base.net.ordinary()
    assert torch.equal(before, after)
    data["ordinary"] = np.array([6, 0])
    with target.open("xb") as output:
        np.savez_compressed(output, **data)
    print(pred.sha(target))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.checkpoint, args.output)
