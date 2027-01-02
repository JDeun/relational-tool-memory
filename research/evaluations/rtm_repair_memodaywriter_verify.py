"""R9559. Validate physical writes, training diagnostics, policy and paired counts."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwinnative_audit import decisions, eq, intervals
from rtm_repair_memodaywriter_audit import check


def replay(bank):
    for k, expected in generate(history.read(9329)["route"], 955101).items():
        eq(bank[k], expected)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    rng = np.random.default_rng(945401)
    eq(
        bank["schedule"].reshape(-1, 5),
        np.stack([rng.permutation(5) for _ in range(512 * 16)]),
    )
    if min(bank["ns"].min(), bank["build"], bank["pages"].min()) <= 0:
        raise ValueError("Invalid SQL timing or storage")
    audit(bank, bank)


def fit_check(train, labels):
    eq(train["loss"].shape, (3, 49, 3))
    eq(train["grad"].shape, (3, 48))
    eq(train["fitPred"].shape, (3, 9, 16, 16))
    if (
        not all(np.isfinite(a).all() for a in train.values())
        or min(train["grad"].min(), train["base"].min(), train["ns"].min()) <= 0
    ):
        raise ValueError("Invalid optimization diagnostics")
    loss, mse, reg = train["loss"].transpose(2, 0, 1)
    np.testing.assert_allclose(loss, mse + 0.01 * reg, atol=1e-7, rtol=0)
    p = np.linspace(0, 1, 9)[:, None, None]
    y = 2 * labels.reshape(16, 16, 2).astype(float) - 1
    target = p * y[..., 0] + (1 - p) * y[..., 1]
    measured = np.square(train["fitPred"].astype(float) - target).mean((1, 2, 3))
    np.testing.assert_allclose(mse[:, -1], measured, atol=1e-6, rtol=0)
    eq(reg[:, 0], 0)
    if (reg[:, -1] <= 0).any() or any(
        (np.linalg.norm(train[k], axis=(1, 2)) == 0).any() for k in "ABVU"
    ):
        raise ValueError("Missing learned residual")


def controls(raw):
    eq(raw["errors"].shape, (16, 9, 2))
    eq(raw["neutral"].shape, (16,))
    eq(raw["unbound"].shape, (24, 3))
    if not all(np.isfinite(x).all() for x in raw.values()) or raw["errors"].min() < 0:
        raise ValueError("Invalid hook diagnostics")
    u = raw["unbound"]
    return bool(
        raw["errors"].max() <= 0.001
        and not raw["neutral"].any()
        and not raw["change"][4].any()
        and np.array_equal(raw["moved"][0, 4], raw["z"].mean(0))
        and not u[:, 0].any()
        and np.array_equal(u[:, 1], u[:, 2])
    )


def report():
    index = m.read(9550)["index"]
    _labels(index, 955001)
    bank = m.read(9551)
    replay(bank)
    score = m.read(9557)["scores"]
    s = m.read(9558)
    decisions(index, bank, bank, score, s)
    intervals(s)
    labels = m.focus.labels(m.focus.read(9267)["train_index"])
    reader = pair.read(9486)
    errors, hooks = [], []
    for i, width in enumerate((1024, 1536)):
        t = m.read(9553 + i)
        fit_check(t, labels)
        raw = m.read(9555 + i)
        eq(raw["x"].shape[-1], width)
        errors.append(check(raw, t, heads(reader, i)))
        eq(raw["pred"], score[i, :8])
        eq(score[i, 8], score[i, 0, ::-1])
        eq(score[i, 9], score[i, 0])
        hooks.append(controls(raw))
    hooks = np.asarray(hooks)
    ok = (
        (s["ci"][:, 0, 0, :, 0] > 0)
        & (s["gain"][:, 0, 0] >= 8)
        & (s["gain"][:, 0, 1] >= -1)
    )
    eq(s["improved"], ok[:, 1] & ok[:, 2] & s["restored"])
    eq(s["superior"], ok[:, 1:].all(-1) & s["restored"])
    return {
        "run": 9559,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9267, 9329, 9486, 9550, 9551, *range(9553, 9559))
        ],
        "layout": "Replayed query transcripts, training loss identity, independent FP64 predictions and shifts, hooks, intervals and decision masks. Saved CUDA tensors checked without re-fitting.",
    }, {
        "reproduced": np.asarray(True),
        "hooks": hooks,
        "scoreError": np.asarray(errors),
        "improved": hooks & s["improved"],
        "superior": hooks & s["superior"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9559, "verify"), *report())
