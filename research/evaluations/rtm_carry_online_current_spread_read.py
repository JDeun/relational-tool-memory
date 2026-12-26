"""R2647. Read the frozen Qwen alarm and joint writes for each new input."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_spread_responses as source
import rtm_carry_online_current_trust_folded as folded
import rtm_carry_online_current_trust_read as prior
import torch

fit = folded.fit
model = fit.model
PATH = source.PATH.with_name("rtm-autoresearch-2647-response-08.npz")


def run(path, lock):
    assert model.sha(source.PATH) == lock and model.sha(fit.PATH) == folded.SOURCE
    prior.check()
    with np.load(source.PATH) as f, np.load(source.source.PATH) as data:
        assert str(f["source"]) == model.sha(source.source.PATH)
        prompt = torch.from_numpy(data["x"][:, :, :4].reshape(-1, 2, 8))
        x = f["x"]
    u, idx = np.unique(x.reshape(-1, 2, 8), axis=0, return_inverse=True)
    rows = torch.from_numpy(u)
    start = perf_counter()
    reader = model.net.Reader(path)
    reduced = folded.Folded(reader)
    before = reader.base.net.ordinary()
    (weights,) = prior.alarm.weights()
    a = torch.from_numpy(weights["internal"])
    assert reader.scale[False] == float(weights["scale"])
    stored = {
        "input": np.array(lock),
        "weights": np.array(folded.SOURCE),
        "names": np.array(fit.READ),
        "unique": np.array(len(u)),
        "scale": np.array(reader.scale[False]),
        "mixed": reader.h[False].numpy(),
    }
    stored["alarm_checks"] = model.audit(reader, prompt[::576], a)
    with np.load(fit.PATH) as ref, torch.no_grad():
        w = torch.from_numpy(ref["internal"])
        stored["checks"] = fit.audit(
            reader, rows[torch.linspace(0, len(u) - 1, 16).long()], w
        )
        stored["setup"] = np.array(perf_counter() - start)
        start = perf_counter()
        raw = torch.cat(
            [
                prior.alarm.fit.scores(reader, b, "internal", a)
                for b in prompt.split(256)
            ]
        )
        stored["alarm"] = raw.reshape(256, 9, 4).numpy()
        stored["alarm_time"] = np.array(perf_counter() - start)
        scores = []
        seconds = []
        for k in (*fit.READ, "folded"):
            matrix = torch.from_numpy(ref[k]) if k in fit.FIT else w
            m, kind = (reduced, "internal") if k == "folded" else (reader, k)
            start = perf_counter()
            values = torch.cat([fit.read(m, b, matrix, kind) for b in rows.split(128)])
            seconds.append(perf_counter() - start)
            assert values.isfinite().all()
            if k in ("relationOff", "experienceOff"):
                assert values.abs().max() < 1e-10
                values.zero_()
            print(k, seconds[-1], flush=True)
            scores.append(values.numpy())
        error = float(abs(scores.pop() - scores[0]).max())
        assert error < 1e-8
        stored["folded_error"] = np.array(error)
        stored["seconds"] = np.array(seconds)
        stored["scores"] = np.stack(scores)[:, idx.ravel()].reshape(
            len(fit.READ), 256, 9, 4, 4
        )
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    stored["ordinary"] = np.array([6, 0])
    return stored


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, run(Path(sys.argv[1]), sys.argv[2]))
