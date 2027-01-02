"""R5572. Test whether recovering a lost association improves later predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_record_match as selector
import torch

s = selector.s
m, r, source = s.m, s.m.r, s.source
REG = selector.REG
LOCK = "7e6aa0dfaaa8b4d75af95f8d15b1ff03b19ceef4bfabf56fdf3f353a89a2e216"
REFERENCE = "5b31f0490d26b48b711bff650ca6fe5db6d833b9c8f116992afd480312b7a85f"
DEST = source.ROOT / "rtm-autoresearch-5572-confirmation-order-recovery.json"
HEADS = (0, 1, 2, 3, 5)
NAMES = (
    *(f"hidden.{label}" for label in selector.NAMES),
    "preMLP.preMLP",
    "coefficients.coefficients",
    "write.write",
    "raw.bilinear",
    "wrong",
    "restored",
    "mixture",
    "anchor",
    "first",
)


def reverse(x):
    if x.shape[-1] != 107:
        raise ValueError("Unexpected trust design")
    return torch.cat(
        (
            x[..., :6],
            x[..., 22:38],
            x[..., 6:22],
            -x[..., 38:54],
            x[..., 54:59],
            x[..., 75:91],
            x[..., 59:75],
            -x[..., 91:],
        ),
        -1,
    )


def pairing(views, coef):
    # The trust design stores D before C. Estimate the probability that the
    # second slot corresponds to the observed reply. Neither the context nor
    # the order-specific difference features enter the matching function.
    if len(views) != 4:
        raise ValueError("Four views required")

    def side(k):
        a = 6 + 16 * k
        b = 59 + 16 * k
        return (views[0][..., a : a + 16], *(x[..., b : b + 16] for x in views))

    return selector.match(selector.difference(side(1), side(0)), coef)


def mix(scores, x, y):
    if (
        scores.shape[0] != 7
        or x.shape != y.shape
        or x.shape[0] != 5
        or scores.shape[1:] != x.shape[1:]
    ):
        raise ValueError("Unexpected recovery shape")
    weights = torch.cat([scores, scores[[1, 2, 3, 5]]])
    which = [0] * 7 + [1, 2, 3, 4]
    return weights * x[which] + (1 - weights) * y[which]


class Study(s.Study):
    def __init__(self, *args, params):
        super().__init__(*args)
        self.params = params
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.err = 0.0

    def __call__(self, i, t, *args):
        key = "betaTransfer" if self.new else "beta"
        weights = self.params[key] if self.new else self.params[key][i]
        self.matching = tuple(torch.tensor(v, dtype=torch.float64) for v in weights)
        return super().__call__(i, t, *args)

    def forecast(self, choices, coeff, a, p, mt):
        views = [x for k, x in enumerate(choices) if k in HEADS]
        switched = [reverse(x) for x in views]
        for v, x in zip(switched, views, strict=True):
            assert torch.equal(reverse(v), x)

        def evaluate(inputs):
            out = []
            for k, x in zip(HEADS, inputs, strict=True):
                pred, w = m.OnsetTrust(coeff[k])(x, a, p, mt)
                out.append(pred)
                if k == 0:
                    rates = w.numpy()
            return torch.stack(out), rates

        direct, rates = evaluate(views)
        opposite, _ = evaluate(switched)
        forward = pairing(views[:4], self.matching)
        backward = pairing(switched[:4], self.matching)
        scored = mix(forward, direct, opposite)
        swapped = mix(backward, opposite, direct)
        self.err = max(
            self.err,
            float(abs(forward + backward - 1).max()),
            float(abs(scored - swapped).max()),
        )
        assert self.err < 1e-12
        restored = mix(torch.ones_like(forward), direct, opposite)[0]
        assert torch.equal(restored, direct[0])
        return np.stack(
            np.broadcast_arrays(
                *scored.numpy(),
                opposite[0].numpy(),
                restored.numpy(),
                mt.numpy(),
                a.numpy(),
                p.numpy(),
            )
        ), rates

    def complete(self, labs, anchor, ref):
        result = m.g.Study.finish(self, labs, anchor)
        del result["counts"]
        result["errors"]["swap"] = self.err
        for name in ("blocks", "guards"):
            x = np.asarray(result[name])[..., -4:]
            y = np.asarray(ref[name])[..., [0, -3, -2, -1]]
            err = float(abs(x - y).max())
            assert err < 1e-12
            result["errors"][name + "R5570"] = err
        means = result["means"]
        peak = max(
            max(ref["means"]),
            ref["thresholdExcludingTarget"],
            max(means[1 : NAMES.index("wrong")]),
        )
        result["thresholdExcludingTarget"] = peak
        result["pass"] = bool(
            means[0] > max(peak, 39.24562571581676e-6) and result["harm"][0] == 0
        )
        result["prediction"] = [means[0] > means[6], means[0] > max(means[7:11])]
        result["vsNeutral"] = (np.array(means) - means[6]).tolist()
        return result


@torch.no_grad()
def report(root):
    assert source.sha(selector.DEST) == LOCK and source.sha(s.DEST) == REFERENCE
    ref, params = [json.loads(p.read_text()) for p in (s.DEST, selector.DEST)]
    assert ref["registration"] == s.REG and params["registration"] == REG
    assert ref["alternative"] == params["source"] == selector.LOCK
    assert ref["files"] == params["files"] == s.hashes()
    assert tuple(ref["names"]) == m.NAMES and tuple(params["names"]) == selector.NAMES
    for a, b in zip(
        zip(*params["beta"], strict=True), params["betaTransfer"], strict=True
    ):
        np.testing.assert_array_equal(np.mean(a, axis=0), b)
    assert source.sha(r.DEST) == m.g.LOCK and source.sha(r.base.DEST) == m.g.DIRECT
    anchor = json.loads(r.DEST.read_text())
    bd = np.asarray(json.loads(r.base.DEST.read_text())["beta"][1])[:, :, 2]
    br = np.asarray(anchor["beta"])[:, 5]
    beta = np.asarray(ref["beta"])
    np.testing.assert_array_equal(beta.mean(0), ref["betaTransfer"])
    fixed = (
        *r.hidden.weights(),
        torch.from_numpy(bd[:, -12:]),
        torch.from_numpy(br[:, :54]),
        beta,
    )
    results = {}
    for group, name in enumerate(("R5264", "R5473")):
        with m.mix.history(4 * group) as z:
            study = Study(group, z, *fixed, params=params)
            labs, _ = r.pool.replay(group, root, source.ROOT, study)
            results[name] = study.complete(labs, anchor[name], ref[name])
    assert s.hashes() == ref["files"]
    return {
        "run": 5572,
        "registration": REG,
        "source": LOCK,
        "reference": REFERENCE,
        "names": NAMES,
        "windows": ref["windows"],
        "axes": {k: ref["axes"][k] for k in ("blocks", "guards")},
        "pass": all(v["pass"] for v in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(p.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
