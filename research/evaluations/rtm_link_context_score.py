"""R1196–97. Verify a training-selected no-op against every original audit hash."""

import argparse
import json

import numpy as np
import rtm_link_context as study
import torch

a, t, test = study.a, study.t, study.test
LOCK = "9cf512e1ef0ae23bcbbed1a28870a050c9ba4546dd6cfb5c600e18b9427d9f12"


def score(obs, u, v, f, tables):
    q = 1 / (1 + (1 - f) / f * np.exp(-obs))
    p = u + (v - u) * q
    i, j = a.I, a.J
    value = (q[:, i] - q[:, j]) ** 2 * ((v - u)[i] ** 2 + (v - u)[j] ** 2)
    z = a.swap.encode(obs)
    out = {}
    for k, tab in tables.items():
        ratio = tab[i, z[:, j]] * tab[j, z[:, i]] / (tab[i, z[:, i]] * tab[j, z[:, j]])
        if k == "no_bit":
            np.testing.assert_array_equal(ratio, np.ones_like(ratio))
            allocation = (ratio * value / 120) @ a.swap.MASK
            out[k] = (allocation.max(1) * 0.5, a.swap.audit.ties(allocation))
        else:
            w = ratio / (120 + ratio.sum(1, keepdims=True))
            allocation = (w * value) @ a.swap.MASK
            out[k + "_value"] = (allocation.max(1), a.swap.audit.ties(allocation))
    return p, out


def report(m=None):
    fit = test.b.fresh.read(study.PATH)
    assert test.digest(fit) == LOCK and fit == study.fit()
    assert all(
        row["index"] == 0 and row["width"] is None for row in fit["rows"].values()
    )
    source = test.b.fresh.read(test.data.PATH)
    assert test.digest(source) == test.direct.SOURCE
    _, feat, cat, flags, _ = study.training()
    x, _, logs, f = study.inputs(source["held"]["x"])
    # Match the shared time prior in R1186, including its summation order.
    drift = float(abs(f - f[:1]).max())
    assert drift <= 1e-12
    z = 2 * np.array(source["held"]["x"])[:, 32:].reshape(192, 32, 2, 4, 2)
    x = np.stack((z[:, :, 0, 0, 1] / (1 - f[0]), z[:, :, 0, 1:, 1].sum(2) / f[0]), -1)
    codes, key = t.codes(m, False)
    if not m:
        codes["no_bit"] = (flags["no_bit"], np.zeros(192, int))
    tables = {}
    for k, (tr, he) in codes.items():
        name = "off" if m else k
        np.testing.assert_array_equal(tr, flags[name])
        width = fit["rows"][name]["width"]
        tables[k] = np.stack(
            [
                study.counts(
                    study.kernel(x[:, i], feat[:, i], he, tr, width), cat[:, i]
                )
                for i in range(32)
            ]
        )
    old = json.loads(
        (
            test.root
            / (
                f"rtm-autoresearch-1187-{m}.json"
                if m
                else "rtm-autoresearch-1186-direct.json"
            )
        ).read_bytes()
    )
    locked = test.b.fresh.read(a.path(m))
    prior = old["choices" if m else "direct"]
    assert test.digest(locked) == prior and len(locked["blocks"]) == 64
    for row in locked["blocks"]:
        assert row["source"] == key
        forecasts = []
        choices = []
        for i in range(32):
            groups = []
            for ids in np.asarray(row["ids"]):
                u, v = x[ids, i].T
                log = logs[ids, i]
                obs = np.vstack([log, log[a.swap.INDEX]])
                groups.append(
                    score(
                        obs,
                        u,
                        v,
                        f[0, i],
                        {k: tab[i, ids] for k, tab in tables.items()},
                    )
                )
            p, b = a.allocate(groups)
            forecasts.append(p)
            choices.append(b)
        for field, items in (("allocation", choices), ("predictions", forecasts)):
            assert {
                k: t.old.study.sha(np.stack([b[k] for b in items])) for k in items[0]
            } == row[field]
    gains = {}
    for k in ("pairs", "mixed"):
        methods = old[k]["methods"]
        name = (m or "codebook") + "_value"
        gains[k] = {
            "gain": methods[name]["gain"],
            "vsPrior": 0.0,
            "winsPrior": 0,
            "vsNoBit": methods[name]["gain"] - methods["no_bit"]["gain"],
        }
    return {
        "run": 1197 if m else 1196,
        "fit": LOCK,
        "model": m,
        "original": prior,
        "source": key,
        "identicalBlocks": len(locked["blocks"]),
        "identicalSteps": 64 * 32,
        "newTargets": 0,
        "priorDrift": drift,
        "pass": all(v["winsPrior"] >= 24 and v["vsPrior"] > 0 for v in gains.values()),
        **gains,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    test.b.decoder.print_report(report(parser.parse_args().model))
