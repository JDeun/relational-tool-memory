"""R2049. Verify frozen R2026 writes on Qwen3.5-2B-Base using training inputs."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_policy as model
import torch

net = model.prior.study.net
base = net.base
qwen = base.attention.qwen
cp = qwen.checkpoint
REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
FILES = {
    **cp.FILES,
    "config.json": "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
    "model.safetensors.index.json": "74d2ddfe79f10f35b27b498632f02b97b60dd9ec39b35d7c5a890c399284e319",
    "model.safetensors-00001-of-00001.safetensors": "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d",
}
WEIGHTS = model.PATH.with_name("rtm-autoresearch-2026-reliability-residual.npz")
LOCK = "3ee8c64c8c36ea4eaaf19aace9744b0a1e1fe9d30ea513977770ca66ef21b7b2"


class Larger(qwen.Frozen):
    """Only the fields needed for last-query attention and ordinary logits."""

    def __init__(self, path):
        self.model, self.tokenizer = cp.load_checkpoint(path)
        self.layer = self.model.get_submodule(qwen.LAYER)
        self.norm = self.model.model.language_model.norm
        self.mlp = self.layer.mlp
        assert [
            self.tokenizer(word, add_special_tokens=False).input_ids
            for word in (" no", " yes")
        ] == [[874], [9542]]
        self.head = self.model.lm_head.weight[[874, 9542]].detach()
        self.shifted = self.mlp.gate_proj.weight.roll(1, 0).contiguous()
        assert self.shifted.shape == (6144, 2048) and self.head.shape == (2, 2048)
        assert not any(p.requires_grad for p in self.model.parameters())


@contextmanager
def active():
    with (
        patch.object(cp, "FILES", FILES),
        patch.object(qwen, "Frozen", Larger),
        patch.object(base, "PROMPT", model.prompt.PROMPT),
        patch.object(base, "WORDS", model.prompt.WORDS),
        patch.object(base, "IDS", model.prompt.IDS),
    ):
        yield


def params():
    assert model.source.sha(WEIGHTS) == LOCK
    assert model.source.sha(model.source.PATH) == model.LOCK
    with np.load(WEIGHTS, allow_pickle=False) as f:
        w = torch.from_numpy(f["internal_weights"])
        divisor = float(f["divisors"][0])
    assert w.shape == (2, 8, 8) and divisor > 0
    return w, divisor


@torch.no_grad()
def probe(path):
    w, divisor = params()
    with np.load(model.source.PATH, allow_pickle=False) as f:
        x = torch.from_numpy(f["x"][f["slot"] != 0])
    assert len(x) == 25462
    sample = x[:: len(x) // 16][:16]
    with torch.enable_grad():
        reader = net.Reader(path)
    before = reader.base.net.ordinary()
    checks = model.prior.audit(reader, sample, w)
    scores = model.read(reader, sample, "internal", w) / divisor
    assert scores.isfinite().all() and scores.abs().max() > 1e-10
    assert torch.equal(before, reader.base.net.ordinary()) and before.shape == (
        6,
        248320,
    )
    return {
        "run": 2049,
        "revision": REVISION,
        "weights": LOCK,
        "source": model.LOCK,
        "ordinary": 6,
        "sample": len(sample),
        "checks": checks,
        "divisor": divisor,
        "scale": reader.scale[False],
        "maxAbsolute": float(scores.abs().max()),
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    with active():
        result = probe(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    print(result)
