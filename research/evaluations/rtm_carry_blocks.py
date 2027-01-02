"""R1597. Cross-fitted active-span masses restricted to the frozen training blocks."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_activity as study
import rtm_carry_direct as direct
import rtm_timing_forecast as timing
import torch

fit, state, b = direct.fit, direct.source.state, study.b
PATH = study.root / "rtm-autoresearch-1597-blocks.npz"


def crop(idle, live, start, length):
    stop = start + length
    assert 0 <= start < stop <= len(idle)
    rows = live[start:stop]
    # A completed span before this block has no trainable score in the block.
    empty = idle[start:stop] + rows[:, :, :, :start].sum((1, 2, 3))
    parts = rows[:, :, start:stop, start:stop].copy()
    parts[:, :, 0] += rows[:, :, :start, start:stop].sum(2)
    i, j = np.triu_indices(length)
    table = np.concatenate(
        (empty[:, None], parts[:, :, i, j].reshape(length, -1, 2)), axis=1
    )
    np.testing.assert_allclose(table.sum((1, 2)), 1, atol=1e-10, rtol=0)
    assert not (parts.sum((1, 2, 4)) * np.triu(np.ones((length, length)), 1)).any()
    assert not (parts[..., 1].sum((1, 2)) * (1 - np.eye(length))).any()
    return table


def prepare(folder):
    data, _ = timing.read()
    assert b.decoder.sha256_file(direct.source.PATH) == fit.DIGEST
    _, indices = fit.load(direct.source.PATH, "cpu")
    idx = indices.numpy()
    order = idx[:, 0] // 64
    starts = idx[order.argsort(), 0] % 64
    tables, labels, check, signals = [], [], [], []
    rng = np.random.default_rng(159701)
    history = state.factors.history
    for i, version, entry, _ in history.entries(0, 4):
        assert (
            i < 4 and version == data["sets"][i]["version"] == (803, 806, 820, 825)[i]
        )
        phase, keys = history.audit.phases(entry["data"])
        assert history.trial.digest(keys) == entry["data"]["attempts"]
        assert phase.shape == (32, 64) and np.isin(phase, range(5)).all()
        labels.append(np.isin(phase, [1, 2]))
        mix = np.array(data["mixtures"][i])
        ratios = study.timed.ratios(mix)
        hazard = study.timed.timing.prior.hazards(np.broadcast_to(mix, (3, 9)))
        expected = np.asarray(data["sets"][i]["x"])
        for g, row in enumerate(study.timed.timing.prior.records(folder, i, i + 1)):
            start = int(starts[i * 32 + g])
            span = slice(start, start + 16)
            none, paths, _ = study.review.spans(row)
            idle, live, _ = study.timed.adjust(none, paths, ratios)
            tables.append(crop(*study.indicator(idle, live), start, 16))
            scores = np.zeros((3, 64, 3))
            scores[1:, span] = rng.normal(size=(2, 16, 3))
            after = state.kernel(row, scores, onset=hazard)[2]
            np.testing.assert_allclose(after[0], expected[g], atol=1e-10, rtol=0)
            check.append(after[:, span, 1:].sum((-1, -2)))
            signals.append(scores[:, span])
        assert len(tables) == (i + 1) * 32
        print(version, len(tables), flush=True)
    tables = np.stack(tables)
    signal = torch.from_numpy(np.stack(signals).reshape(-1, 16, 3)).requires_grad_()
    pred = fit.intervals(signal, torch.from_numpy(tables).repeat_interleave(3, dim=0))
    error = abs(pred.detach().numpy().reshape(128, 3, 16) - np.stack(check)).max()
    assert error < 1e-10
    for k in range(15):
        (grad,) = torch.autograd.grad(pred[:, k].sum(), signal, retain_graph=True)
        assert grad.isfinite().all() and not grad[:, k + 1 :].any()
    active = np.stack(labels).reshape(-1)[idx]
    print("error", error, "active", active.sum(), "total", active.size)
    return {"table": tables[order], "indices": idx, "active": active}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    doc = prepare(parser.parse_args().folder)
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as old:
        for k, v in doc.items():
            np.testing.assert_array_equal(v, old[k])
    fit.load(PATH, "cpu")
    print(b.decoder.sha256_file(PATH))
