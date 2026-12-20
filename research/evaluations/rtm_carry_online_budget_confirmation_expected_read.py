"""R5574. Contrast the observed cause read with the expected alternative read."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_order_recovery as recovery
import rtm_carry_online_budget_confirmation_read_decomposition as audit
import torch

s, m, source = audit.s, audit.s.m, audit.source
REG = audit.REG
LOCK = "fcf33bc22cf2ddb572c26ad3e2456799826ba589bb082c234f966a465c860e89"
RECOVERY = "dfb9d32274266e0837422fdf2a8ff94f083841880bd240611b99d3b705a1618a"
DEST = source.ROOT / "rtm-autoresearch-5574-confirmation-expected-read.json"
MODES = ("expected", "reversed", "half", "actual", "full")
NAMES = tuple(f"{mode}.{v}" for mode in MODES[:-1] for v in m.VIEWS[:5]) + m.NAMES


def current(q, steps, t, h, b, k):
    due = steps[h, 5] + 2
    next_step = steps[h, 6]
    if (k < due).any():
        raise ValueError("The verifying reply has not arrived")
    write = ((next_step > due) & (next_step <= k)).astype(int)
    prob = torch.from_numpy(q[write, t, h, b])
    if not ((prob > 0) & (prob < 1)).all():
        raise ValueError("Expected interior probability")
    return prob


def blend(x, w):
    if (
        x.ndim != 3
        or x.shape[-1] != 107
        or w.shape != x.shape[1:2]
        or x.dtype != w.dtype
        or not ((w >= 0) & (w <= 1)).all()
    ):
        raise ValueError("Invalid alternative weight")
    d, c = x[..., 59:75], x[..., 75:91]
    weight = w[None, :, None]
    before = torch.where(weight == 1, d, torch.lerp(c, d, weight))
    return torch.cat((x[..., :59], before, c, ((c - before) * 100).tanh()), -1)


def decisions(views, coef, a, p, mt, q):
    base, _ = m.predictions(views, coef, a, p, mt)
    rows = []
    for k, w in enumerate(
        (1 - q, q, torch.full_like(q, 0.5), torch.zeros_like(q), torch.ones_like(q))
    ):
        for j in range(5):
            x = blend(views[j], w)
            if k == 4:
                assert torch.equal(x, views[j])
                continue
            y, rate = m.OnsetTrust(coef[j])(x, a, p, mt)
            if k == j == 0:
                rates = rate.numpy()
            rows.append(y.numpy())
    return np.concatenate([np.stack(rows), base]), rates


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.beta = self.beta[:, 0]
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))

    def __call__(self, i, t, d, *args):
        if t == 0:
            with np.load(s.alt.causes.DEST) as f:
                self.prob = f[f"probability{i + 4 * self.new}"]
        self.q = current(self.prob, self.z[f"steps{i}"], t, *d["index"])
        return super().__call__(i, t, d, *args)

    def forecast(self, choices, coeff, a, p, mt):
        return decisions(list(choices), coeff, a, p, mt, self.q)

    def finalize(self, labs, anchor, refs):
        ref = refs[0]
        x = m.g.Study.finish(self, labs, anchor)
        del x["counts"]
        for key in ("blocks", "guards"):
            err = float(
                abs(np.array(x[key])[..., -len(m.NAMES) :] - np.array(ref[key])).max()
            )
            assert err < 1e-12
            x["errors"][key + "R5570"] = err
        return x


@torch.no_grad()
def report(root):
    assert source.sha(audit.DEST) == LOCK and source.sha(s.DEST) == audit.LOCK
    assert (
        source.sha(recovery.DEST) == RECOVERY
        and source.sha(s.alt.causes.DEST) == s.alt.LOCK
    )
    check, ref, old = [
        json.loads(p.read_text()) for p in (audit.DEST, s.DEST, recovery.DEST)
    ]
    assert (
        check["registration"] == REG
        and check["source"] == old["reference"] == audit.LOCK
    )
    assert ref["files"] == s.hashes() and ref["alternative"] == s.alt.LOCK
    assert tuple(ref["names"]) == m.NAMES and tuple(old["names"]) == recovery.NAMES
    results = s.prior.s.proj.replay(root, [ref] * 3, Study)
    for name, x in results.items():
        y = x["means"]
        prior = old[name]
        peak = max(max(y[1:]), prior["thresholdExcludingTarget"], max(prior["means"]))
        x["thresholdExcludingTarget"] = peak
        x["pass"] = bool(x["pass"] and y[0] > peak)
        x["prediction"] = [
            y[0] > y[NAMES.index("disabled")],
            y[0] > y[NAMES.index("half.hidden")],
        ]
    return {
        "run": 5574,
        "registration": REG,
        "source": LOCK,
        "reference": audit.LOCK,
        "recovery": RECOVERY,
        "names": NAMES,
        "windows": ref["windows"],
        "axes": old["axes"],
        "pass": all(x["pass"] for x in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(p.parse_args().root)
    m.r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
