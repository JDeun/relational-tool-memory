"""R5307. Rotate both stored writes as well as the three order-dependent reads."""

import json

import numpy as np
import rtm_carry_online_budget_repair_common as partial
import torch

REG = "a13f9c2fdf0b6fb6b1e50a2178afffeb7263ca11"
LOCK = "13820f27f4568c4a9a89f8e7ee4b8a9ae55883823173da4ebc1d7d8ee0af4d4d"
risk, f, base = partial.risk, partial.f, partial.base
SOURCE = f.ROOT / "rtm-autoresearch-5306-repair-common.json"


def rotate(shared, turn):
    if shared.ndim != 2 or shared.shape[1] != 43:
        raise ValueError("Expected 11 observations and two 16-coordinate writes")
    x = shared.copy()
    for start in (15, 31):
        x[:, start : start + 3] = np.roll(shared[:, start : start + 3], turn, axis=1)
    return x


def aligned(obs, writes):
    _, initial, current, shared, _, _ = obs
    variants = []
    for r in range(3):
        a = rotate(shared, r)
        for start, idx in ((11, initial), (27, current)):
            np.testing.assert_array_equal(
                a[:, start : start + 16], writes[r, idx].reshape(len(idx), 16)
            )
        np.testing.assert_array_equal(a[:, :11], shared[:, :11])
        np.testing.assert_array_equal(rotate(a, -r), shared)
        variants.append(a)
    return variants


def score(orders, obs, model, signal, one, y, stack, raw, other):
    ix, initial, current, _, delta, _ = obs
    out = []
    for r, shared in enumerate(orders):
        s = np.roll(signal, -r, axis=0)
        np.testing.assert_array_equal(np.roll(s, r, axis=0), signal)
        rel = risk.relation(s, initial, current)
        np.testing.assert_allclose(
            rel, risk.relation(signal, initial, current, r), rtol=0, atol=1e-14
        )
        x = np.column_stack([shared, rel])
        anchor = one.copy()
        anchor[ix] = risk.evaluate(model, x, one[ix], delta)
        a = stack.copy()
        a[1] = anchor
        pred = partial.routed.combine(a, np.roll(raw, -r, 0), np.roll(other, -r, 0))
        out.append(partial.routed.anchor.score(y[:, None], one, pred).mean(-1))
    return np.stack(out)


class Study:
    def __init__(self, writes):
        self.writes = writes
        self.orders = None
        self.rows = {}
        self.seen = set()
        self.changed = 0
        self.key = None

    def __call__(
        self,
        i,
        name,
        j,
        k,
        obs,
        models,
        reads,
        one,
        y,
        stack,
        raw,
        other,
        old,
        test,
        tables,
        cuts,
    ):
        if self.key != (i, name):
            self.orders = aligned(obs, self.writes[i])
            self.key = i, name
        tag = (i, name, j, k)
        assert tag not in self.seen
        self.seen.add(tag)
        gain = score(
            self.orders,
            obs,
            models[1, k, 1],
            reads[:, 1, k, 1],
            one,
            y,
            stack,
            raw,
            other,
        )
        np.testing.assert_array_equal(old[0], gain[0])
        np.testing.assert_array_equal(old[:, 5:8], gain[:, 5:8])
        self.changed += int((abs(old[1:, 1] - gain[1:, 1]) > 1e-14).sum())
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            sl = slice(e * 128, (e + 1) * 128)
            part = slice(128 * i, 128 * (i + 1))
            p, m = base.decisions(test[key][1], tables, cuts, k, part)
            w = test[key][0][part]
            row = self.rows.setdefault(
                key,
                {
                    "paired": np.zeros((16, 2, 2, 9)),
                    "repaired": np.zeros((16, 2, 3, 7, 3)),
                },
            )
            for a, r in enumerate(base.RATES):
                v, _ = partial.corrected(gain[:, :, sl], p[1], m[1], r)
                row["paired"][4 * i : 4 * i + 4, a, j] += (v * w).reshape(
                    9, 4, 32, 9
                ).sum((2, 3)).T / (5 * 16)
            if j == 0:
                for q, g in enumerate((old, gain)):
                    delta, _ = base.differences(g[:, :3, sl] * 64, p, m)
                    row["repaired"][4 * i : 4 * i + 4, q] += (delta * w).reshape(
                        3, 7, 3, 4, 32, 9
                    ).sum((-1, -2)).transpose(3, 0, 1, 2) / 5


@torch.no_grad()
def report():
    assert f.pred.sha(SOURCE) == LOCK
    path = f.ROOT / "rtm-autoresearch-5305-repair-routed-outcomes.json"
    assert f.pred.sha(path) == partial.LOCK
    prev = json.loads(path.read_text())
    common = json.loads(SOURCE.read_text())
    with np.load(risk.transfer.QWEN) as doc:
        writes = [doc[f"writes{i}"] for i in range(4)]
    study = Study(writes)
    partial_out = partial.report(observer=study)
    assert len(study.seen) == 80
    error = 0.0
    blocks = {}
    repair = {}
    for key, row in study.rows.items():
        original = np.array([r["sum"] for r in prev["blocks"][key]])
        error = max(error, float(abs(original - row["repaired"][:, 0]).max()))
        error = max(
            error,
            float(
                abs(np.array(common["blocks"][key]) - partial_out["blocks"][key]).max()
            ),
        )
        corrected = row["repaired"][:, 1]
        parts = corrected.sum(0)
        counts = np.array(prev["results"][key]["counts"])
        weight = np.array([[1 - r, r / 2, r / 2] for r in base.RATES])
        avg = (
            np.einsum("ar,rmp->amp", weight, parts)[:, None]
            / counts[None, :, None, None]
        )
        repair[key] = {
            "expected": avg.tolist(),
            "components": (parts / (16 * 1024)).tolist(),
            "counts": counts.tolist(),
            "blocks": corrected.tolist(),
        }
        blocks[key] = row["paired"].tolist()
    assert error < 1e-12 and len(blocks) == 4, error
    paired = partial.summarize(blocks)
    return {
        "run": 5307,
        "registration": REG,
        "sources": [partial.LOCK, LOCK],
        "exploratory": True,
        "draws": partial.DRAWS,
        "seeds": partial.SEEDS,
        "error": error,
        "rates": base.RATES,
        "arms": partial.routed.ARMS,
        "methods": partial.routed.NAMES,
        "policies": base.NAMES,
        "predictors": partial.prev.PREDICTORS,
        "changed": study.changed,
        "blocks": blocks,
        "paired": paired,
        "repair": {"results": repair, **base.assess(repair)},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
