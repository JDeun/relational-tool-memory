"""R5558. Reversible suspension from observed suffix support, without outcome labels at decision time."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_probability_projection as proj
import torch

from research.runtime.rtm_confirmation_support import SupportTrace, log_answer

hzn, m, r = proj.hzn, proj.m, proj.r
source = m.source
REG = "91a436f7bc458ebe453b5308b4f718e8de854051"
LOCK = "24522337a05be4ed59d94eca3103b8cbb10b4033db54ca4b1d816e6ca7f80b34"
DEST = source.ROOT / "rtm-autoresearch-5558-confirmation-support.json"
ROUTES = tuple("resume." + x for x in m.NAMES[:-1]) + ("permanent", "instant")
NAMES = (*ROUTES, *m.NAMES)
METRICS = ("mass", "vsFirst", "vsAlways", "vsPermanent", "vsDisabled", "vsCoefficients")
STATES = ("uninterrupted", "paused", "restored")


def verify_log(q, onset, duration):
    # Recover all four answer probabilities separately, then average under
    # the posterior with the first answer only, without using the second twice.
    logq = log_answer(q, onset, duration)
    first = np.stack(
        [np.zeros_like(q), onset[0, 0], duration[0], duration[0] + onset[1, 0]]
    )
    second = np.stack(
        [np.zeros_like(q), onset[0, 1], duration[1], duration[1] + onset[1, 1]]
    )
    conditional = q * np.exp(second - first)
    if not ((conditional > 0).all() and (conditional <= 1 + 1e-10).all()):
        raise ValueError("Impossible hypothesis")
    mass = np.exp(first - first.max(0))
    check = np.log((mass * conditional).sum(0) / mass.sum(0))
    err = float(abs(check - logq).max())
    assert err < 1e-10
    return logq, err


def trajectory(logq, due):
    if (
        logq.ndim != 4
        or due.shape != (logq.shape[1],)
        or not ((due >= 0) & (due < logq.shape[-1])).all()
    ):
        raise ValueError("Invalid arrival")
    state = SupportTrace(np.zeros(logq.shape[:-1]))
    data = []
    for k in range(logq.shape[-1]):
        current = np.where(k >= due[None, :, None], logq[..., k], 0.0)
        state.initial = np.where(k == due[None, :, None], current, state.initial)
        data.append(np.stack(state.observe(current), axis=-1))
    return np.stack(data, axis=-2)


def panel(j):
    i = j % 4
    read = r.pool.fixed.transfer.read if j >= 4 else source.read
    with (
        read(f"{5233 + i}-replication-inputs") as inp,
        read(f"{5241 + i}-variance-scores") as f,
        read(f"{5247 + i}-variance-value") as doc,
    ):
        steps, flips = inp["steps"], inp["flips"]
        due = steps[:, 5] + 2
        live = np.broadcast_to(
            np.arange(64) >= due[None, :, None, None], (2, 256, 9, 64)
        )
        bit = ((flips[None, :, :, None] >> 5) & 1).astype(bool)
        p, r0, r1 = doc["values"]
        assert not doc["values"][..., ~live].any()
        first = f["one"]
        both = f["pairs"][..., 5, :]
        branch_error = max(
            float(abs((p * r1 + (1 - p) * r0 - first)[live]).max()),
            float(abs((np.where(bit, r1, r0) - both)[live]).max()),
        )
        assert branch_error < 1e-10
        q = np.where(bit, p, 1 - p)
    _, onset, duration = m.score.read(j)
    logq = np.zeros_like(q)
    logq[live], err = verify_log(q[live], onset[:, :, live], duration[:, live])
    trace = trajectory(logq, due)
    assert not trace[~live].any()
    assert not trace[:, due == 63].any()
    assert not np.take_along_axis(trace, due[None, :, None, None, None], axis=3).any()
    # Intervene on all observations from a fixed cut without touching prior decisions.
    for cut in (32, 56, 63):
        changed = logq.copy()
        changed[..., cut:] = -0.25
        np.testing.assert_array_equal(
            trajectory(changed, due)[..., :cut, :], trace[..., :cut, :]
        )
    prefix = m.mix.factor.panel.prefix
    audit = np.concatenate((logq[..., None], trace), axis=-1).transpose(1, 2, 3, 0, 4)
    count, gap = prefix.audit(audit, steps, flips)
    assert count > 0 and gap < 1e-10
    return trace, {
        "forecastError": branch_error,
        "mixtureError": err,
        "prefixCount": count,
        "prefixError": gap,
        "last": int((due == 63).sum()),
    }


def switches(pred, trace):
    if trace.shape != (pred.shape[-1], 4) or pred.shape[0] != len(m.NAMES):
        raise ValueError("Unaligned support")
    held, ever, instant = trace[:, 1:].astype(bool).T
    if (held & ~ever).any():
        raise ValueError("Invalid memory state")
    first = pred[-1]
    controls = np.where(held, first, pred[:-1])
    out = np.concatenate(
        (
            controls,
            np.stack([np.where(flag, first, pred[0]) for flag in (ever, instant)]),
        )
    )
    return out, np.stack([~ever, held, ever & ~held])


class Study(hzn.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.beta = self.beta[:, 0]
        self.observed = np.zeros((4, 256, len(STATES), len(METRICS)))
        self.extra = np.zeros((*self.out.shape[:-1], len(ROUTES)))
        self.checks = []

    def __call__(self, i, t, *args):
        if t == 0:
            self.trace, info = panel(i + 4 * self.new)
            self.checks.append(info)
        return super().__call__(i, t, *args)

    def record(self, i, t, d, active, pred, rates, y, w, sel):
        h, b, k = d["index"]
        trace = self.trace[t, h, b, k]
        act, state = switches(pred, trace)
        p = pred[-1]
        gain = (act - p) * (2 * y - act - p)
        self.extra[i, t] += sel @ np.einsum("urn,lrn->unl", w, gain)
        x = act[0]
        terms = np.stack(
            [
                np.ones_like(x),
                *(
                    (x - z) * (2 * y - x - z)
                    for z in (p, pred[0], act[-2], act[7], act[2])
                ),
            ]
        )
        path = np.einsum("urn,lrn->ln", w, terms) / (4 * 64)
        for a, mask in enumerate(state):
            for l, row in enumerate(path):
                self.observed[i, :, a, l] += np.bincount(
                    h, weights=mask * row, minlength=256
                )

    def finalize(self, labs, anchor, refs):
        self.out = np.concatenate((self.extra, self.out), axis=-1)
        doc = m.g.Study.finish(self, labs, anchor)
        del doc["counts"]
        for key in ("blocks", "guards"):
            err = float(
                abs(
                    np.asarray(doc[key])[..., len(ROUTES) :] - np.asarray(refs[0][key])
                ).max()
            )
            assert err < 1e-12
            doc["errors"][key + "Prior"] = err
        total = self.observed.mean((0, 1))
        np.testing.assert_allclose(
            total[:, 0].sum(),
            refs[0]["rateMass"] / (4 * 256 * 64 * 4),
            atol=1e-12,
            rtol=0,
        )
        means = np.array(doc["means"])
        expected = means[0] - means[[-1, len(ROUTES), len(ROUTES) - 2, 7, 2]]
        np.testing.assert_allclose(total[:, 1:].sum(0), expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(total[[0, 2], 2], 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(total[:2, 3], 0, atol=1e-12, rtol=0)
        doc["states"] = total.tolist()
        doc["histories"] = self.observed.tolist()
        doc["supported"] = (self.observed[..., 0] > 0).sum((0, 1)).tolist()
        doc["checks"] = self.checks
        env = np.asarray(doc["byEnvironment"])
        doc["prediction"] = [
            bool(env[1, 0] > env[1, len(ROUTES)]),
            bool(means[0] > means[len(ROUTES) - 2]),
        ]
        return doc


def report(root):
    assert source.sha(proj.DEST) == LOCK
    prior = json.loads(proj.DEST.read_text())
    digest, refs = proj.references()
    assert digest == prior["sources"] and prior["registration"] == proj.REG
    results = proj.replay(root, refs, Study)
    for name, x in results.items():
        peak = max(
            max(x["means"][1:]),
            max(prior[name]["means"]),
            prior[name]["thresholdExcludingTarget"],
        )
        x["thresholdExcludingTarget"] = peak
        x["pass"] = bool(x["pass"] and x["means"][0] > peak)
    return {
        "run": 5558,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "windows": prior["windows"],
        "metrics": METRICS,
        "states": STATES,
        "axes": {
            "blocks": prior["axes"]["blocks"],
            "guards": prior["axes"]["guards"],
            "histories": "panel history state metric",
            "states": "state metric",
        },
        "pass": all(z["pass"] for z in results.values()),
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
