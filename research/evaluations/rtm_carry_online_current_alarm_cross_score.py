"""R2331–2332. Attribute changes to training and to inference with a paired factorial design."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_cross as cross
import torch

test = cross.fit.test
old = test.old
trial = test.trial
PAIRS = {
    "trainAtInternal": (2, 0),
    "trainAtMixed": (3, 1),
    "readAtInternal": (1, 0),
    "readAtMixed": (3, 2),
    "diagonal": (3, 0),
}
SCORE = cross.PATH.with_name("rtm-autoresearch-2328-sharp.json")
REF = "4b1b39e4c7f9a32ffad67d531b4755df0ce7c9e7a9cf5f1fec16f817e733790e"


def decompose(loss):
    assert loss.shape[0] == 4
    d = {k: loss[a] - loss[b] for k, (a, b) in PAIRS.items()}
    d["interaction"] = d["trainAtInternal"] - d["trainAtMixed"]
    for a, b in (
        ("trainAtInternal", "readAtMixed"),
        ("trainAtMixed", "readAtInternal"),
    ):
        np.testing.assert_allclose(d[a] + d[b], d["diagonal"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        d["interaction"], d["readAtInternal"] - d["readAtMixed"], rtol=0, atol=1e-13
    )
    return d


def read(lock):
    assert (
        cross.model.sha(cross.PATH) == lock
        and cross.model.sha(cross.fit.PATH) == cross.LOCK
    )
    assert cross.model.sha(cross.study.INPUT) == cross.study.SOURCE
    with (
        np.load(cross.PATH) as f,
        np.load(cross.fit.PATH) as g,
        np.load(cross.study.INPUT) as x,
    ):
        assert str(f["weights"]) == cross.LOCK and str(f["input"]) == cross.study.SOURCE
        assert tuple(f["names"]) == cross.NAMES and f["checks"].shape == (2, 6)
        assert abs(f["checks"]).max() < 1e-8 and abs(f["off"]).max() < 1e-10
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        z = f["scores"]
        assert z.shape == (4, 384, 9, 3) and np.isfinite(z).all()
        off = np.log((x["x"][..., 0, 5] + 1e-5) / (float(g["cut"]) + 1e-5))
        saved = dict(zip(cross.fit.READ, g["scores"], strict=True))
        for idx, k in ((0, "internal"), (1, "linearized"), (3, "mixed")):
            np.testing.assert_allclose(z[idx], saved[k], atol=1e-8, rtol=0)
            np.testing.assert_array_equal(
                off + 2 * np.tanh(z[idx]) >= 0, off + 2 * np.tanh(saved[k]) >= 0
            )
        return old.decisions(off + 2 * np.tanh(z))


def report(replay, lock):
    steps, flips, _ = trial.verify(*replay)
    options = read(lock)
    policies = dict(zip(cross.NAMES, options, strict=True))
    fp, _, audit = test.dev.select_all(replay[1], steps, flips, policies)
    review = trial.review
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    selected = np.stack([fp[k] for k in cross.NAMES])
    loss = (selected - y) ** 2
    risks, masks = review.previous.risks(selected)
    assert cross.model.sha(SCORE) == REF
    prev = json.loads(SCORE.read_text())["profiles"]["0.8B"]["brier"]
    for idx, k in ((0, "sharp_internal"), (1, "sharp_linearized"), (3, "sharp_mixed")):
        assert abs(float(risks[idx].mean()) - prev[k]) < 1e-13
    effects = decompose(loss)
    draws = review.paired.draws()
    rows = {}
    for k, v in effects.items():
        delta = np.einsum("hpt,p->ht", v, test.W).reshape(3, 128, 64)
        row = {
            phase: trial.compare(delta, masks[phase], draws)
            for phase in test.dev.PHASES
        }
        if k in PAIRS:
            a, b = PAIRS[k]
            change = options[a] != options[b]
            assert not v[~change].any()
            row["changed"] = float((change @ test.W).mean())
            row["histories"] = int(change.any(-1).sum())
        rows[k] = row
    checks = {}
    average = {}
    for key in ("train", "read"):
        group = [r for name, r in rows.items() if name.startswith(key + "At")]
        assert len(group) == 2
        checks[key] = all(
            r[ph]["bounds"][0] > 0 for ph in test.dev.PHASES for r in group
        )
        average[key] = sum(r["changed"] for r in group) / 2
    return {
        "run": 2332,
        "source": lock,
        "weights": cross.LOCK,
        "audit": audit,
        "draws": len(draws),
        "effects": rows,
        "checks": checks,
        "meanChanged": average,
        "brier": dict(zip(cross.NAMES, risks.mean((1, 2, 3)).tolist(), strict=True)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
