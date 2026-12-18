"""R2148. Reconstruct corrected streams from received bits, independent of table lookup."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_review_delayed as trial
import torch

inputs = trial.inputs
model = trial.model
read = trial.read
PATH = trial.PATH.with_name("rtm-autoresearch-2148-independent.npz")
TIME = trial.PATH.with_name("rtm-autoresearch-2148-independent-times.npy")


def corrected(bits, mask, j):
    received = bits ^ inputs.old.mix.MASKS[mask]
    received[j] = bits[j]
    return received


def replay(choices, steps, flips):
    with np.load(inputs.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    indices = []
    paths = []
    assignments = np.full(choices.shape, -1, int)
    for i, (args, slots, bits) in enumerate(inputs.timeline.held_rows(saved)):
        np.testing.assert_array_equal(steps[i], args[3])
        seen = {}
        for r, mask in enumerate(flips[i]):
            for k, j in enumerate(choices[:, i, r]):
                if j < 0 or steps[i, j] + 2 >= 64 or not inputs.old.mix.MASKS[mask, j]:
                    continue
                clean = corrected(bits, mask, j)
                key = tuple(clean)
                if key not in seen:
                    seen[key] = len(paths)
                    indices.append(i)
                    paths.append(inputs.trace(args, slots, clean))
                assignments[k, i, r] = seen[key]
        if (i + 1) % 64 == 0:
            print(i + 1, "independent", len(paths), flush=True)
    x, q, stats = map(np.stack, zip(*paths, strict=True))
    return x, q, stats, np.array(indices), assignments


def reconstruct(s, q, stats, t):
    # Directly paint each interval instead of gathering precomputed predictions.
    result = np.broadcast_to(stats[None, :, :, 2], (len(s), *stats.shape[:2])).copy()
    for i, ts in enumerate(t):
        for j, start in enumerate(ts):
            end = ts[j + 1] if j < 7 else 64
            logits = q[i, j] * np.tanh(s[:, i, j, 0] - s[:, i, j, 1])
            m, h, p = stats[i, start:end].T
            e = np.exp(logits[:, None])
            result[:, i, start:end] = ((p - h) + e * h) / ((1 - m) + e * m)
    return result


def validate(data, doc):
    idx = doc["assignments"]
    q = data["forecast"]
    choices = data["choices"]
    steps = data["steps"]
    mask = data["arrived"]
    assert np.array_equal(idx >= 0, mask < 64)
    np.testing.assert_array_equal(doc["ordinary"], [6, 0])
    assert doc["checks"].shape == (6,) and abs(doc["checks"]).max() < 1e-8
    assert idx.max() + 1 == len(doc["history"])
    before = 0.0
    after = 0.0
    for k, i, r in np.ndindex(idx.shape):
        j = choices[k, i, r]
        due = steps[i, j] + 2 if j >= 0 else 64
        v = q[:, k, i, r]
        base = q[:, -1, i, r]
        before = max(before, float(abs(v[:, :due] - base[:, :due]).max()))
        if idx[k, i, r] < 0:
            np.testing.assert_array_equal(v, base)
        else:
            a = idx[k, i, r]
            assert doc["history"][a] == i and due == mask[k, i, r]
            after = max(
                after, float(abs(v[:, due:] - doc["prediction"][:, a, due:]).max())
            )
    assert before == 0 and after <= 1e-9
    return before, after


def run(path, lock):
    assert (
        model.sha(trial.PATH) == lock
        and model.sha(read.pair.WEIGHTS) == read.repair.WEIGHT
    )
    assert model.sha(inputs.old.PATH) == inputs.timeline.SOURCE
    with np.load(trial.PATH) as f:
        data = {k: f[k] for k in ("steps", "flips", "choices", "forecast", "arrived")}
    start = perf_counter()
    x, q, stats, history, idx = replay(data["choices"], data["steps"], data["flips"])
    elapsed = perf_counter() - start
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    rows = torch.from_numpy(x.reshape(-1, 2, 8))
    scores = []
    timings = [elapsed]
    with np.load(read.pair.WEIGHTS) as w, torch.no_grad():
        checks = model.audit(
            reader,
            rows[torch.linspace(0, len(rows) - 1, 16).long()],
            torch.from_numpy(w["internal"]),
        )
        for k in read.NAMES:
            weight = torch.from_numpy(w["internal" if k == "relationOff" else k])
            start = perf_counter()
            y = torch.cat([model.read(reader, b, weight, k) for b in rows.split(192)])
            timings.append(perf_counter() - start)
            scores.append(y.reshape(*x.shape[:-2]).numpy())
    assert torch.equal(before, reader.base.net.ordinary())
    pred = reconstruct(np.stack(scores), q, stats, data["steps"][history])
    doc = {
        "source": np.array(lock),
        "prediction": pred,
        "history": history,
        "assignments": idx,
        "ordinary": np.array([6, 0]),
        "checks": checks,
    }
    print("max errors", validate(data, doc), flush=True)
    model.save(PATH, doc)
    if not TIME.exists():
        with TIME.open("xb") as f:
            np.save(f, np.asarray(timings))


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
