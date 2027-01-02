"""R1465. Bind one selected signed answer per policy before scoring outcomes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_one_receipt as plan
import torch

trial, b, digest = plan.trial, plan.b, plan.digest
panel = trial.panel
PATH = trial.root / "rtm-autoresearch-1465-open.json.gz"


def verify(doc):
    assert doc["run"] == 1464 and doc["parents"] == [plan.fit.LOCK, plan.LOCK]
    source = b.fresh.read(plan.fit.four.PATH)
    prev = b.fresh.read(plan.fit.PATH)
    assert digest(source) == plan.fit.LOCK and digest(prev) == plan.LOCK
    signal = doc["signals"]
    np.testing.assert_allclose(
        np.array(signal[plan.PRIMARY]).reshape(-1, 2),
        prev["signals"],
        atol=1e-8,
        rtol=0,
    )
    w, p = [np.array(source["held"][k]) for k in ("mass", "forecast")]
    values, base, conditional = plan.controls(prev, w, p, signal)
    assert base.tolist() == doc["direct"] and conditional.tolist() == doc["conditional"]
    assert plan.freeze(values, base, conditional) == doc["policies"]
    return base, conditional


def selected(current, origins, which, side):
    assert side in (0, 1) and which in (0, 1)
    idx = which ^ int(side)
    return panel.receipt.open_record(origins[idx], current, idx)


def answers(obs, policies):
    actions = {k: np.array(t["actions"]) for k, t in policies.items()}
    output = {k: [] for k in policies}
    for item in obs["entries"]:
        v = item["version"]
        with trial.fresh.active(v):
            for _, s, origins, j in panel.assigned(v, item["data"]):
                for k, rows in actions.items():
                    side = rows[len(output[k]), 1]
                    output[k].append(bool(selected(s, origins, j, side)))
    assert all(len(v) == 256 for v in output.values())
    return output


def resolve(doc, a):
    assert set(a) == set(doc["policies"])
    base, conditional = map(np.array, (doc["direct"], doc["conditional"]))
    out = {}
    for name, row in doc["policies"].items():
        forks = plan.paths(base, conditional, np.array(row["actions"]))
        assert digest(forks.tolist()) == row["branches"]
        yes = np.asarray(a[name])
        assert yes.dtype == bool and yes.shape == (256,)
        out[name] = np.where(yes[:, None], forks[..., 1], forks[..., 0])
    return out


def audit(obs, doc, actual, pred):
    # Read both stored receipts only after all choices and predictions are fixed.
    flags = []
    for item in obs["entries"]:
        v = item["version"]
        with trial.fresh.active(v):
            for _, s, origins, j in panel.assigned(v, item["data"]):
                pair = [
                    panel.receipt.open_record(origin, s, k)
                    for k, origin in enumerate(origins)
                ]
                flags.append([bool(pair[j]), bool(pair[1 - j])])
    flags = np.asarray(flags)
    assert flags.shape == (256, 2)
    raw, other = plan.fit.parent.inputs()
    for k, row in doc["policies"].items():
        t, j = np.asarray(row["actions"]).T
        np.testing.assert_array_equal(flags[np.arange(256), j], actual[k])
        expected = []
        for idx, side in enumerate(j):
            entry = (raw, other)[side][idx // 16]["predictions"]
            on = "force" if actual[k][idx] else "ignore"
            forecast = np.array(entry["prior_compat"][idx % 16])
            forecast[t[idx] :] = entry[on][idx % 16][t[idx] :]
            expected.append(forecast)
        np.testing.assert_allclose(pred[k], expected, atol=1e-9, rtol=0)
    return flags


def run(head):
    trial.verify.publication(
        [
            plan.PATH,
            plan.fit.PATH,
            plan.fit.four.PATH,
            panel.OBS,
            Path(plan.__file__),
            Path(__file__),
        ],
        head,
    )
    doc = b.fresh.read(plan.PATH)
    verify(doc)
    obs = b.fresh.read(panel.OBS)
    assert digest(obs) == b.fresh.read(panel.DIRECT)["observations"]
    ans = answers(obs, doc["policies"])
    pred = resolve(doc, ans)
    flags = audit(obs, doc, ans, pred)
    return {
        "run": 1465,
        "publication": head,
        "choices": digest(doc),
        "answers": ans,
        "predictions": {k: digest(v.tolist()) for k, v in pred.items()},
        "truthForAudit": flags.tolist(),
        "selectedChecks": len(ans) * len(flags),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert not PATH.exists()
    result = run(args.publication)
    b.fresh.write(PATH, result)
    assert result == b.fresh.read(PATH)
    print(digest(result), result["selectedChecks"])
