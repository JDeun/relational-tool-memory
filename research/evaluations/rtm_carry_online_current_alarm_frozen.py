"""R2277–2278. Freeze decisions after at most three prefix scores, before labels."""

import sys

import numpy as np
import rtm_carry_online_current_alarm_read as read
import rtm_carry_online_current_alarms as dev
import torch

data = read.data
model = read.model
PATH = data.PATH.with_name("rtm-autoresearch-2278-alarm-frozen.npz")
TABLES = dev.ARCHIVES["2184-tables"][1]
CUTS = dev.ARCHIVES["2180-thresholds"][1]
MIX = ("internal", "relationOff", "direct", "mlp")
PURE = (*read.NAMES, *("table_" + k for k in TABLES), *CUTS, "slot4")
BLENDED = tuple("mix_" + k for k in MIX)
NAMES = (*PURE, *BLENDED, "none")
SOURCES = {
    name: PATH.with_name("rtm-autoresearch-" + name + ".npz")
    for name in dev.ARCHIVES
    if not name.startswith("2162")
}


def calibration():
    for name, path in SOURCES.items():
        assert model.sha(path) == dev.ARCHIVES[name][0]
    with np.load(SOURCES["2184-tables"]) as t, np.load(SOURCES["2180-thresholds"]) as c:
        assert tuple(t["names"]) == TABLES
        return {k: t[k] for k in ("bounds", *TABLES)}, c["cuts"]


def tables(table, error):
    bins = np.searchsorted(table["bounds"], error, side="left")
    return np.stack(
        [
            np.broadcast_to(table["constant"], error.shape),
            np.broadcast_to(table["ordinal"][:3], error.shape),
            table["risk"][bins],
            table["joint"][np.arange(3), bins],
        ]
    )


def first_alarm(values):
    assert values.shape[-1] == 3 and np.isfinite(values).all()
    hit = values >= 0
    return np.where(hit.any(-1), hit.argmax(-1), 3)


def policies(error, raw, cut, table, cuts):
    assert raw.shape == (len(read.NAMES), *error.shape)
    assert error.shape[-1] == 3 and not raw[read.NAMES.index("relationOff")].any()
    offset = np.log((error + 1e-5) / (cut + 1e-5))
    adj = 2 * np.tanh(raw)
    lookup = tables(table, error)
    blend = (
        adj[[read.NAMES.index(k) for k in MIX]] + lookup[TABLES.index("ordinal")]
    ) / 2
    logits = np.concatenate(
        [
            offset + adj,
            offset + lookup,
            error[None] - cuts[:, None, None, None],
            -np.ones_like(offset[None]),
            offset + blend,
        ]
    )
    selected = first_alarm(logits)
    assert selected.shape == (len(NAMES) - 1, *error.shape[:-1])
    np.testing.assert_array_equal(
        selected[read.NAMES.index("relationOff")], first_alarm(error - cut)
    )
    return np.concatenate([selected, np.full_like(selected[:1], -1)])


def check_scores(x, raw, w):
    assert raw.shape == (5, 256, 9, 3) and np.isfinite(raw).all()
    flat = torch.from_numpy(x.reshape(-1, 2, 8))
    z = model.write(flat, torch.from_numpy(w["direct"]))
    prod = z[..., 0] * z[..., 1]
    d = prod[:, ::2] - prod[:, 1::2]
    np.testing.assert_allclose(
        raw[1].ravel(), (d[:, 3] - d.mean(-1)).numpy(), atol=1e-10, rtol=0
    )
    for i, k in ((2, "mlp"), (3, "constant")):
        ref = read.fit.scores(None, flat, k, torch.from_numpy(w[k]))
        np.testing.assert_allclose(raw[i].ravel(), ref.numpy(), atol=1e-12, rtol=0)


def forecast(base, branches, steps, choices):
    h = np.arange(len(steps))[:, None]
    j = choices.clip(min=0)
    start = np.where(choices >= 0, steps[h, j], 64)
    after = np.arange(64) >= start[..., None] + 2
    selected = branches[h, np.arange(base.shape[1]), j]
    return start, np.where(after, selected, base)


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
        x = f["x"][:, :, :3]
        check_scores(x, raw, w)
        choices = policies(x[..., 0, 5], raw, float(w["cut"]), *calibration())
        steps, flips = f["steps"], f["flips"]
        start, p = forecast(f["base"], f["verified"], steps, choices)
        np.testing.assert_array_equal(p[-1], f["base"])
    assert np.all((choices[:-1] >= 0) & (choices[:-1] < 4)) and np.all(
        choices[-1] == -1
    )
    assert (
        p.shape == (len(NAMES), 256, 9, 64)
        and p.min() >= -1e-12
        and p.max() <= 1 + 1e-12
    )
    for a, t, j in zip(p, start, choices, strict=True):
        visible = np.where(np.arange(64) >= t[..., None], j[..., None] + 1, 0)
        count, err = data.inputs.twin.prior.prefix.audit(
            np.stack([visible, a], axis=-1), steps, flips
        )
        assert count > 0 and err < 1e-10
    return {
        "source": np.array(lock),
        "names": np.array(NAMES),
        "choices": choices,
        "start": start,
        "flips": flips,
        "forecast": p,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
