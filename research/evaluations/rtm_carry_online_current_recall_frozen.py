"""R2393–2394. Lock one retrospective retrieval per history before labels."""

import sys

import numpy as np
import rtm_carry_online_current_recall_read as read
import rtm_carry_online_current_recall_score as study
import torch

data, model = read.data, read.model
NAMES = (
    "latest",
    "first",
    "receipt",
    "updated",
    "information",
    "internal",
    "direct",
    "mlp",
)
SCHEDULES = ("alarm", "fourth")
PATH = data.PATH.with_name("rtm-autoresearch-2394-recall-frozen.npz")


def check_scores(x, raw, w):
    assert raw.shape == (5, 256, 9, 4) and np.isfinite(raw).all() and not raw[-1].any()
    flat = torch.from_numpy(x.reshape(-1, 2, 8))
    z = model.write(flat, torch.from_numpy(w["direct"]))
    prod = z[..., 0] * z[..., 1]
    diff = prod[:, ::2] - prod[:, 1::2]
    np.testing.assert_allclose(
        raw[1].ravel(), (diff[:, 3] - diff.mean(-1)).numpy(), atol=1e-10, rtol=0
    )
    for j, k in ((2, "mlp"), (3, "constant")):
        ref = read.fit.scores(None, flat, k, torch.from_numpy(w[k]))
        np.testing.assert_allclose(raw[j].ravel(), ref.numpy(), atol=1e-12, rtol=0)


def forecasts(grid, x, base, branches, steps, flips, raw, cut):
    corrections = dict(zip(read.NAMES[:3], 2 * np.tanh(raw[:3]), strict=True))
    logits = np.log((x[..., 0, 5] + 1e-5) / (cut + 1e-5)) + corrections["internal"]
    early = study.test.old.decisions(logits[..., :3])
    stops = np.stack([early, np.full_like(early, 3)])
    choices = []
    preds = []
    audits = []
    h, p = np.indices(early.shape)
    for stop in stops:
        chosen = study.choices(grid, stop, corrections)
        assert tuple(chosen) == NAMES
        when = steps[h, stop]
        after = np.arange(64) >= when[..., None] + 2
        per_policy = []
        for j in chosen.values():
            assert ((j >= 0) & (j <= stop)).all()
            pred = np.where(after, branches[h, p, j], base)
            assert (
                np.isfinite(pred).all()
                and pred.min() >= -1e-12
                and pred.max() <= 1 + 1e-12
            )
            visible = np.where(np.arange(64) >= when[..., None], j[..., None] + 1, 0)
            count, err = study.trial.prefix.audit(
                np.stack([visible, pred], -1), steps, flips
            )
            assert count > 0 and err < 1e-10
            audits.append(err)
            per_policy.append(pred)
        preds.append(np.stack(per_policy))
        choices.append(np.stack(list(chosen.values())))
    return {
        "forecast": np.stack(preds),
        "choices": np.stack(choices),
        "stop": stops,
        "base": base,
        "audit": np.array(audits),
    }


COMPACT = study.test.PATHS["0.8B"]


def compact_score(x, w):
    assert model.sha(COMPACT) == study.test.LOCKS[0]
    with np.load(COMPACT) as f:
        assert str(f["weights"]) == read.LOCKS[0] and float(w["scale"]) == float(
            f["scale"]
        )
        a, b = w["internal"]
        h = f["mixed"][3] / float(f["scale"])
        matrix = a @ h @ b.T
        np.testing.assert_allclose(matrix, f["compact"], rtol=1e-12, atol=1e-12)
        left, right = x[..., 0, :], x[..., 1, :]
        approx = ((left @ f["compact"]) * right).sum(-1)
        full = (((left @ a) @ h) * (right @ b)).sum(-1)
        np.testing.assert_allclose(approx, full, rtol=0, atol=1e-10)
        return approx


def ablate(result, f, scores):
    steps, flips = f["steps"], f["flips"]
    h, p = np.indices(flips.shape)
    grid = f["grid"]
    base, branches = f["base"], f["verified"]
    choices = []
    outputs = []
    for stop in result["stop"]:
        adj = {"compact": 2 * np.tanh(scores)}
        j = study.choices(grid, stop, adj)["compact"]
        when = steps[h, stop]
        after = np.arange(64) >= when[..., None] + 2
        pred = np.where(after, branches[h, p, j], base)
        visible = np.where(np.arange(64) >= when[..., None], j[..., None] + 1, 0)
        count, err = study.trial.prefix.audit(
            np.stack([visible, pred], -1), steps, flips
        )
        assert count > 0 and err < 1e-10
        choices.append(j)
        outputs.append(pred)
    result.update(
        compact=np.stack(outputs),
        compact_choice=np.stack(choices),
        compact_score=scores,
    )


def prepare(lock):
    assert model.sha(read.PATH) == lock
    with np.load(read.PATH) as f:
        assert str(f["source"]) == model.sha(data.PATH)
        assert tuple(f["names"]) == read.NAMES and tuple(f["weights"]) == read.LOCKS
        assert f["checks"].shape == (1, 6) and abs(f["checks"]).max() < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        raw = f["scores"]
    (w,) = read.weights()
    with np.load(data.PATH) as f:
        data.verify(f)
        x = f["x"][:, :, :4]
        check_scores(x, raw, w)
        result = forecasts(
            f["grid"],
            x,
            f["base"],
            f["verified"],
            f["steps"],
            f["flips"],
            raw,
            float(w["cut"]),
        )
        ablate(result, f, compact_score(x, w))
    result.update(
        source=np.array(lock), names=np.array(NAMES), schedules=np.array(SCHEDULES)
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
