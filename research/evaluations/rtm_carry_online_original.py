"""R2082. Exploratory paired contrasts for the two unchanged R2077 readouts."""

import json

import numpy as np
import rtm_carry_transfer_prospective_trial as trial
import torch

LOCK = "a65f91e7e42a3c692970798445b8b6fb4bb7aede07f57b6561548c50cd98f6b8"
SOURCE = trial.seal.SEAL.with_name("rtm-autoresearch-2077-transfer-trial.json")


def compare(p, y, record):
    names = trial.study.NAMES
    weight = trial.study.previous.scenarios()["mixture"]
    result = {}
    for i, period in enumerate(("usual", "shifted")):
        ix = slice(i * 128, (i + 1) * 128)
        loss = np.einsum(
            "ahpt,p->aht", (p[:, ix] - y[ix, None, :]) ** 2, weight, optimize=True
        )
        ref = record["rows"]["large"]["policy"][period]["cases"]["mixture"]
        np.testing.assert_allclose(
            loss.mean((1, 2)), [ref["brier"][n] for n in names], atol=1e-14, rtol=0
        )
        draws = trial.study.previous.old.draws(trial.seal.SEEDS[i])

        def effect(k, base, loss=loss, draws=draws):
            diff = loss[names.index(base)] - loss[names.index(k)]
            return trial.study.previous.old.effect(
                diff, np.ones_like(diff, bool), draws
            )

        assert effect("expire", "keep") == ref["gain"]["keep"]
        rows = {}
        for k, control in (("original08", "simple08"), ("original2B", "simple2B")):
            rows[k] = {
                base: effect(k, base) for base in ("keep", "direct", control, "expire")
            }
        rows["size"] = effect("original2B", "original08")
        result[period] = rows
    return result


def report():
    assert trial.seal.sha(SOURCE) == LOCK
    record = json.loads(SOURCE.read_text())
    items, key, p, _ = trial.seal.load()
    assert key == record["seal"]
    y = []
    for item in items:
        v = item["version"]
        path = trial.seal.target(v)
        assert trial.seal.sha(path) == record["sources"][str(v)]["sha256"]
        labels, _ = trial.decode(item, trial.panel.b.fresh.read(path), key)
        y.append(labels)
    for k in ("original08", "original2B", "keep", "simple08", "simple2B", "direct"):
        a, b = p["forecast"][:, trial.study.NAMES.index(k)]
        np.testing.assert_array_equal(a, b)
    return {
        "run": 2082,
        "exploratory": True,
        "source": LOCK,
        "rows": compare(p["forecast"][1], np.concatenate(y), record),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
