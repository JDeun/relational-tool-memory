"""R1786. Test the relative attention odds of two episodes under a changed query."""

import sys
from pathlib import Path

import rtm_trust_cause_slot_net as slots
import torch

attention = slots.attention


def interact(z):
    return torch.cat([z[..., :7] * z[..., 7:], z[..., 7:]], -1)


class Reader(slots.Reader):
    def logits(self, z, swap=False):
        return super().logits(interact(z), swap)

    def full(self, z):
        return super().full(interact(z))


def contrasts(v):
    return v[..., 1:7] - v[..., :1]


@torch.no_grad()
def check(model):
    generator = torch.Generator().manual_seed(178601)
    z = torch.randn(8, 8, 8, generator=generator, dtype=torch.float64) * 0.3
    neg = z.clone()
    neg[..., 7] *= -1
    muted = z.clone()
    muted[..., 7] = 0
    all_z = torch.cat([z, neg, muted])
    baseline = contrasts(model.base.mass.log())
    checks = {}
    for kind in ("plain", "product"):
        saved = []

        def record(_mod, _args, out, saved=saved):
            saved.append(out[1][:, :, -1, slots.POSITIONS].detach())

        with model.base.attn.register_forward_hook(record):
            if kind == "plain":
                slots.Reader.full(model, all_z)
                inputs = all_z
            else:
                model.full(all_z)
                inputs = interact(all_z)
        assert len(saved) == 1
        probs = saved[0]
        assert probs.shape == all_z.shape and probs.min() > 0
        mass = model.base.mass
        multiplier = (4 * inputs.tanh()).exp()
        expected = (
            mass * multiplier / (1 + ((multiplier - 1) * mass).sum(-1, keepdim=True))
        )
        torch.testing.assert_close(probs, expected, rtol=0, atol=1e-12)
        ratio = contrasts(probs.log()) - baseline
        error = (ratio - contrasts(4 * inputs.tanh())).abs().max().item()
        positive, negative, zero = ratio.chunk(3)
        delta = (positive - negative).abs().max().item()
        assert error < 1e-10
        if kind == "plain":
            assert delta < 1e-10 and (zero - positive).abs().max() < 1e-10
        else:
            assert delta > 1e-3 and (negative + positive).abs().max() < 1e-10
            assert zero.abs().max() < 1e-10
        checks[kind] = {
            "maxFormulaError": error,
            "maxProbabilityError": float((probs - expected).abs().max()),
            "maxLogOddsChange": delta,
            "maxAtZero": float(zero.abs().max()),
        }
    return checks


def probe(path):
    model = Reader(path)
    before = model.base.net.ordinary()
    checks = check(model)
    err = slots.probe(model)
    assert torch.equal(before, model.base.net.ordinary())
    return {
        "run": 1786,
        "revision": slots.base.attention.qwen.checkpoint.REVISION,
        "model": slots.base.attention.qwen.checkpoint.MODEL,
        "prompt": slots.PROMPT,
        "positions": slots.POSITIONS,
        "scale": [model.scale[False], model.scale[True]],
        "formula": checks,
        "cacheAndDerivativeErrors": err,
        "ordinary": list(before.shape),
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    slots.base.b.decoder.print_report(probe(Path(sys.argv[1])))
