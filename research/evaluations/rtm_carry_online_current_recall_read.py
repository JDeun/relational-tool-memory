"""R2392. Evaluate all four records for the retrieval trial."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_deadline_fit as anchor
import rtm_carry_online_current_recall_inputs as data
import torch

model = data.model
fit = anchor.fit
PATH = data.PATH.with_name("rtm-autoresearch-2392-recall-read.npz")
TIME = PATH.with_suffix(".json")
LOCKS = ("f432ba08b3b665eb3b3510c2957ba470e8a3f16b6628de0c7a941ad8de2c97a2",)
NAMES = fit.NAMES


def weights():
    docs = []
    for p, lock in zip((anchor.WEIGHTS,), LOCKS, strict=True):
        assert model.sha(p) == lock
        with np.load(p) as f:
            assert (
                tuple(f["names"]) == fit.FIT
                and str(f["prompt"]) == model.net.base.PROMPT
            )
            np.testing.assert_array_equal(f["ids"], model.net.base.IDS)
            docs.append({k: f[k] for k in f.files})
    return docs


@torch.no_grad()
def run(path, lock):
    assert model.sha(data.PATH) == lock
    with np.load(data.PATH) as f:
        data.verify(f)
        x = torch.from_numpy(f["x"][:, :, :4].reshape(-1, 2, 8))
    (w,) = weights()
    start = perf_counter()
    # Frozen reader initialization calibrates an input gradient, without fitting.
    with torch.enable_grad():
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    probe = x[torch.linspace(0, len(x) - 1, 16).long()]
    assert reader.scale[False] == float(w["scale"])
    checks = [model.audit(reader, probe, torch.from_numpy(w["internal"]))]
    times = {"setupAndChecks": perf_counter() - start, "read": {}}
    values = []
    for kind in NAMES:
        a = torch.from_numpy(w["internal" if kind == "relationOff" else kind])
        start = perf_counter()
        s = torch.cat([fit.scores(reader, b, kind, a) for b in x.split(256)])
        times["read"][kind] = perf_counter() - start
        values.append(s.numpy().reshape(256, 9, 4))
        print(kind, times["read"][kind], flush=True)
    assert abs(values[4]).max() < 1e-10
    values[4].fill(0)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    model.save(
        PATH,
        {
            "source": np.array(lock),
            "names": np.array(NAMES),
            "weights": np.array(LOCKS),
            "ordinary": np.array([6, 0]),
            "scores": np.stack(values),
            "checks": np.stack(checks),
        },
    )
    if not TIME.exists():
        TIME.write_text(
            json.dumps(times, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
