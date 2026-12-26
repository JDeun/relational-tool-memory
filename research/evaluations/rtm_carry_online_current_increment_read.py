"""R3078. Frozen alarm shared by all treatments. Read neutral records and confirmed errors."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_increment_evidence as evidence
import torch

data, fit, model = evidence.data, evidence.fit, evidence.model
earlier = evidence.previous.earlier
prior = earlier.read
PATH = data.PATH.with_name("rtm-autoresearch-3078-response-08.npz")


@torch.no_grad()
def run(checkpoint, lock):
    assert not PATH.exists() and model.sha(evidence.EXPORT) == lock
    prior.check()
    with np.load(evidence.EXPORT) as src, np.load(data.PATH) as d:
        x = src["x"]
        for key, v in evidence.export(x).items():
            np.testing.assert_array_equal(src[key], v)
        prompt = torch.from_numpy(d["x"][:, :, :4].reshape(-1, 2, 8))
    with torch.enable_grad():
        reader = model.net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    with np.load(prior.REFERENCE.PATHS["0.8B"]) as ref:
        assert reader.scale[False] == float(ref["scale"])
        np.testing.assert_array_equal(reader.h[False].numpy(), ref["mixed"])
    (w,) = prior.alarm.weights()
    a = torch.from_numpy(w["internal"])
    assert reader.scale[False] == float(w["scale"])
    checks = model.audit(reader, prompt[::576], a)
    start = perf_counter()
    alarm = torch.cat(
        [prior.alarm.fit.scores(reader, b, "internal", a) for b in prompt.split(256)]
    )
    seconds = perf_counter() - start
    scores, times, audit = evidence.read.evaluate(reader, torch.from_numpy(x))
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    model.save(
        PATH,
        {
            "input": np.array(lock),
            "alarm": alarm.reshape(256, 9, 4).numpy(),
            "alarm_checks": checks,
            "alarm_time": np.array(seconds),
            "checks": audit,
            "names": np.array(fit.READ),
            "seconds": times,
            "ordinary": np.array([6, 0]),
            "scores": scores,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
