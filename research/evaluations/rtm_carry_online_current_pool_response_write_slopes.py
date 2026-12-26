"""R2835–2837. Matched pair of internal reads before vs after new evidence."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_response_write_score as study
import torch

fit = study.fit
PATH = fit.PATH.with_name("rtm-autoresearch-2837-slopes.npz")
LOCK = "0ddd55ed541f040e59e74e68116e893a9f8eea02da88f1e689b3b6a2b89d1ece"
METHODS = {"actual": 0.0, "wide": 1 / 8, "local": 1 / 1024}


def inputs(pair, d):
    if d == 0:
        return pair
    assert 0 < d <= 1
    v = pair.clone()
    v[..., 0, 1, 4] = d
    v[..., 1, 1, 4] = -d
    return v


@torch.no_grad()
def measure(reader, pairs, weight, expected):
    checks = []
    out = []
    times = {}
    for name, d in METHODS.items():
        batch = inputs(pairs, d).reshape(-1, 2, 8)
        assert batch.shape == (27648, 2, 8)
        start = perf_counter()
        raw = torch.cat(
            [fit.joint.read(reader, b, weight, "internal") for b in batch.split(256)]
        )
        times[name] = perf_counter() - start
        print(name, times[name], flush=True)
        assert raw.isfinite().all()
        score = raw.reshape(384, 9, 4, 2, 4).numpy()
        if name == "actual":
            np.testing.assert_allclose(score, expected, atol=1e-10, rtol=0)
        checks.append(
            fit.joint.audit(
                reader, batch.reshape(-1, 2, 2, 8)[::1728].reshape(16, 2, 8), weight
            )
        )
        out.append(score)
    return np.stack(out), np.stack(checks), times


def run(path):
    assert not PATH.exists() and not PATH.with_suffix(".json").exists()
    assert fit.model.sha(fit.PATH) == LOCK
    pairs = torch.from_numpy(fit.inputs(False)[0])
    with np.load(fit.PATH) as f:
        w = torch.from_numpy(f["internal"])
        expected = f["scores"][0]
    reader = fit.model.net.Reader(path)
    before = reader.base.net.ordinary()
    scores, checks, times = measure(reader, pairs, w, expected)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    fit.model.save(
        PATH,
        {
            "scores": scores,
            "checks": checks,
            "source": np.array(LOCK),
            "names": np.array(list(METHODS)),
            "steps": np.array(list(METHODS.values())),
            "ordinary": np.array([6, 0]),
        },
    )
    with PATH.with_suffix(".json").open("x") as file:
        print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=file)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
