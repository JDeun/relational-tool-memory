"""R3219–3222. Skip reads outside a guaranteed bound before calling the reader."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_second_exhaustive as prior
import torch

a = prior.allpairs
trial = a.trial
fit = trial.fit
model = fit.model
PATH = fit.PATH.with_name("rtm-autoresearch-3222-second-skip.npz")
LOCK = "26f1b3da040a524f5513425be39a5117ec81700e3841dd8da0d2dcad7010150d"
CAP = 0.08
SCALE = 16


def margin(e):
    return np.log(e + 1e-5)


def decide(d, left, right):
    return np.sign(d + np.clip(SCALE * (np.tanh(left) - np.tanh(right)), -CAP, CAP))


def paired(b, x, read, skip):
    d = b[:, 0] - b[:, 1]
    active = abs(d) <= CAP if skip else np.ones_like(d, dtype=bool)
    choice = np.sign(d)
    if active.any():
        scores = read(x[active].reshape(-1, 2, 8)).reshape(-1, 2)
        choice[active] = decide(d[active], scores[:, 0], scores[:, 1])
    return choice, active


def inputs():
    assert (
        model.sha(fit.PATH) == a.data.SCORES
        and model.sha(fit.old.base.PATH) == fit.old.INPUT
    )
    with np.load(fit.PATH) as f, np.load(fit.old.base.PATH) as ref:
        idx = f["unique"][f["index"]]
        np.testing.assert_array_equal(idx, ref["index"][..., -1])
        rows = ref["x"][idx[:, :, :, 0]]
        weights = {k: torch.from_numpy(f["w_" + k]) for k in ("internal", "direct")}
        saved = {k: f[k][f["index"][:, :, :, 0]] for k in weights}
    ids = []
    for n in trial.study.data.RUNS:
        d = trial.study.data.inputs(n)[0]
        assert not d["flips"][:, 0].any()
        ids.append(trial.pair.order(n))
    index = np.stack(ids)
    i = np.arange(len(ids))[:, None, None]
    t = np.arange(2)[None, :, None]
    selector = (i, t, index[:, None, :])
    x = rows[selector].reshape(-1, 2, 2, 8)
    scores = {k: v[selector].reshape(-1, 2) for k, v in saved.items()}
    b = margin(x[:, :, 1, 3])
    assert b.shape == (1536, 2)
    return b, x, scores, weights


@torch.no_grad()
def measure(reader, b, x, w, k, skip):
    calls = []

    def read(rows):
        calls.append(len(rows))
        values = torch.cat(
            [
                model.read(reader, batch, w, k)
                for batch in torch.from_numpy(rows).split(256)
            ]
        )
        return values.numpy()

    start = perf_counter()
    choice, active = paired(b, x, read, skip)
    elapsed = perf_counter() - start
    assert sum(calls) == 2 * active.sum()
    return choice, active, elapsed


def run(path):
    b, x, saved, weights = inputs()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    out = {"b": b, "source": np.array(a.data.SCORES)}
    times = {}
    for k, w in weights.items():
        expected = decide(b[:, 0] - b[:, 1], saved[k][:, 0], saved[k][:, 1])
        for skip in (False, True):
            key = k + ("_skip" if skip else "_all")
            measure(reader, b, x, w, k, skip)
            times[key] = []
            for _ in range(3):
                choice, active, elapsed = measure(reader, b, x, w, k, skip)
                np.testing.assert_array_equal(choice, expected)
                times[key].append(elapsed)
            print(key, active.sum(), np.median(times[key]), flush=True)
            out[key] = choice
            if skip:
                out["active"] = active
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    out["ordinary"] = np.array([6, 0])
    model.save(PATH, out)
    if not PATH.with_suffix(".json").exists():
        PATH.with_suffix(".json").write_text(
            json.dumps(times, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
