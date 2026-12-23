"""R8576. Independent choice, receipt, timestamp, and paired accuracy audits."""

import numpy as np
import rtm_repair_memodayrank_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodayrank_grade import recount
from rtm_repair_memodayrank_math import audit
from rtm_repair_memodayrank_text import bank
from rtm_repair_memodayscope_verify import ridge


def inspect(raw, orders, pred, signs, name):
    for key, value in raw.items():
        if key.startswith(("s0_", "s1_", "s2_")):
            np.testing.assert_array_equal(value, orders[name + "_" + key], strict=True)
    info = audit(raw, orders)
    test = orders["test"]
    margins = np.vstack((ridge(raw["h"], signs), ridge(raw["final"], signs)))
    # Independently address the archived day logits with an explicit order loop.
    for seed in range(3):
        sg = raw["scores"][seed]
        winner = raw["values"][seed].argmax(-1)
        off = raw["off"][0].argmax(-1)
        index = np.arange(256)
        for o, (a, b) in enumerate(test):
            days = np.array([a, b])
            s, z, h, m, f = days[(sg < 0).astype(int)]
            direct = days[(margins < 0).astype(int)]
            chosen = winner[0, index, s]
            static, matched, proxy, reverse = days[(raw["extra"][seed] < 0).astype(int)]
            results = np.stack(
                (
                    chosen,
                    winner[0, index, z],
                    winner[0, index, m],
                    h,
                    m,
                    *direct,
                    z,
                    f,
                    off,
                    np.where(s == a, off, chosen),
                    np.where(s == b, off, chosen),
                    s,
                    winner[1, index, s],
                    winner[2, index, s],
                    winner[0, index, np.where(s == a, b, a)],
                    winner[0, index, static],
                    matched,
                    proxy,
                    winner[0, index, reverse],
                )
            )
            np.testing.assert_array_equal(results, pred[seed, :, :, o])
    diffs = []
    throughput = []
    for b in ("1", "8"):
        p, o = raw["p" + b], raw["o" + b]
        decisions = np.stack([pred[0, j, p, o] for j in (0, 14, 19, 20)], axis=1)
        diffs.append((decisions != raw["pred" + b]).sum((0, 2)))
        rate = int(b) * 1000 / raw["time" + b][:, :, 0].mean(0)
        throughput.append(rate)
    info.update(
        timedMismatch=np.stack(diffs), throughput=np.stack(throughput), ridge=margins
    )
    return info


def report():
    public, orders, frozen, score = [data.read(n) for n in (8570, 8571, 8574, 8575)]
    train, test = _recover(orders, "train"), _recover(orders, "test")
    t = np.arange(128)
    signs = np.where((t % 2) == (t // 2 % 2), 1, -1)
    np.testing.assert_array_equal(signs, frozen["signs"])
    np.testing.assert_array_equal(orders["trainY"], train.T[(signs < 0).astype(int)])
    ids = {text: i for i, text in enumerate(bank())}
    canonical = np.array([ids[k] for k in public["prompts"]])
    recovered = recount(frozen["prediction"], test, canonical)
    for k, x in recovered.items():
        np.testing.assert_allclose(x, score[k], atol=1e-11, rtol=1e-12, err_msg=k)
    runs = [
        inspect(data.read(n), orders, frozen["prediction"][j], signs, data.MODELS[j])
        for j, n in enumerate((8572, 8573))
    ]
    out = {k: np.stack([r[k] for r in runs]) for k in runs[0]}
    np.testing.assert_array_equal(out["timedMismatch"], score["timedMismatch"])
    np.testing.assert_allclose(out["throughput"], score["cost_rps"], rtol=1e-12)
    np.testing.assert_allclose(out["ridge"], frozen["ridge"], rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(
        score["finalErrors"],
        score["sourceErrors"] - score["writeFix"] + score["writeBreak"],
    )
    proxy_errors = (frozen["prediction"][:, :, 20] != score["target"]).sum(axis=(2, 3))
    np.testing.assert_array_equal(
        score["sourceErrors"], proxy_errors - score["proxyFix"] + score["proxyBreak"]
    )
    out["consistent"] = (
        out["within"]
        & (out["extraChanges"] == 0).all((1, 2))
        & (out["scoreChanges"] == 0).all((1, 2))
        & (score["restoreError"] == 0).all(1)
        & (score["disabledMax"] == 0).all(1)
        & (out["liveChanges"] == 0).all((1, 2))
        & (out["receiptChanges"] == 0).all((1, 2))
    )
    out["candidate"] = out["consistent"] & recovered["eligible"]
    return {
        "run": 8576,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8570, 8571, 8572, 8573, 8574, 8575)],
        "models": data.MODELS,
        "layout": "Recount by wording identity and policy flip, compare SQL reconstruction, margins and three live edits. Source steering logits are checked against native passes, not regenerated without the model. Cost valid only where timedMismatch is zero.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8576, "verify"), *report())
