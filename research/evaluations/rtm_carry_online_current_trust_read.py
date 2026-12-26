"""R2456. Frozen alarm, original and paired trust reads on one Qwen checkpoint."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_recall_read as alarm
import rtm_carry_online_current_trust_centered as paired
import rtm_carry_online_current_trust_isotonic as cal
import rtm_carry_online_current_trust_responses as responses
import torch

data = responses.source
port = paired.port
model = port.model
fit = paired.fit
PATH = data.PATH.with_name("rtm-autoresearch-2456-response-08.npz")
TIME = PATH.with_suffix(".json")
PAIR = "6484767f6710b43e48cff41d897606c235bc1d07a0d5b425a0530d2595d2c8d7"
CAL = "692091a2cc1317ddd2620117a44a38125c0d9ceba085cbe577e1920a129700c6"
LOCKS = (port.LOCK, PAIR, CAL, *alarm.LOCKS)
APPROACHES = {"original": port.WEIGHTS, "paired": paired.PATH}
REFERENCE = paired.train.old.score.test


def check():
    for path, lock in zip(
        (*APPROACHES.values(), cal.PATH, alarm.anchor.WEIGHTS), LOCKS, strict=True
    ):
        assert model.sha(path) == lock
    assert model.sha(REFERENCE.PATHS["0.8B"]) == REFERENCE.LOCKS[0]


@torch.no_grad()
def run(checkpoint, lock):
    check()
    assert model.sha(responses.PATH) == lock
    with np.load(responses.PATH) as f, np.load(data.PATH) as raw:
        assert str(f["source"]) == model.sha(data.PATH)
        x = torch.from_numpy(f["x"])
        prompt = torch.from_numpy(raw["x"][:, :, :4].reshape(-1, 2, 8))
    start = perf_counter()
    with torch.enable_grad():
        reader = model.net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    with np.load(REFERENCE.PATHS["0.8B"]) as ref:
        assert reader.scale[False] == float(ref["scale"])
        np.testing.assert_array_equal(reader.h[False].numpy(), ref["mixed"])
    times = {"setup": perf_counter() - start}
    stored = {
        "source": np.array(lock),
        "locks": np.array(LOCKS),
        "names": np.array(fit.READ),
    }
    (w,) = alarm.weights()
    a = torch.from_numpy(w["internal"])
    assert reader.scale[False] == float(w["scale"])
    stored["alarm_checks"] = model.audit(reader, prompt[::576], a)
    start = perf_counter()
    raw = torch.cat(
        [alarm.fit.scores(reader, b, "internal", a) for b in prompt.split(256)]
    )
    times["alarm"] = perf_counter() - start
    stored["alarm"] = raw.reshape(256, 9, 4).numpy()
    for k, path in APPROACHES.items():
        with np.load(path) as f:
            doc = {key: f[key] for key in fit.FIT}
            times[k] = fit.predict(reader, doc, x)
            for key in ("linearized_matrix", "mixed_matrix"):
                np.testing.assert_array_equal(doc[key], f[key])
            for key in ("checks", "scores"):
                stored[k + "_" + key] = doc[key]
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    stored["ordinary"] = np.array([6, 0])
    model.save(PATH, stored)
    if not TIME.exists():
        with TIME.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
