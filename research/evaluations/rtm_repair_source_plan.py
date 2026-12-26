"""R6099. Freeze repair predictions and inspections before new interventions."""

import json

import numpy as np
import rtm_repair_fresh as fresh
import rtm_repair_shared_plan as prior
import rtm_trace_suspend_ordinary as ordinary
import torch

PINS = prior.PINS
io = fresh.io
old = prior.old
ARMS = old.ARMS
READERS = prior.READERS
WORLDS = ("clean", "allSwapped", "separateSwapped", "commonSwapped", "oneWithinCommon")
POLICIES = ("one", "all", "common", "fallback")
DEST = fresh.file(6099, "source-plan")


def external(trained, signals, off):
    # Reuse the original 32-row scale even when applying the opposite memory.
    dev = torch.from_numpy(trained["score"][3, :32]).float()
    scale = dev.square().mean().sqrt().clamp_min(1e-7)
    base = torch.from_numpy(off).float() / scale
    scores = []
    for sign in (1, -1):
        z = torch.cat([torch.from_numpy(signals) * sign, base[:, None]], 1)

        def layer(prefix, x=z):
            w, b = (torch.from_numpy(trained[prefix + k]) for k in ("weight", "bias"))
            return torch.nn.functional.linear(x, w, b)

        logistic = layer("logistic_").flatten()
        outside = layer("outside_2.", layer("outside_0.").tanh()).flatten()
        scores.append(torch.stack([*z[:, :2].T, logistic, outside]).double().numpy())
    return np.stack(scores), scale.item()


def forecasts(i, a, slopes, *, cohort=fresh, data_id=6096, tag="fresh"):
    name = fresh.MODELS[i]
    trained = io.load(fresh.file(6082 + i, "fit-" + name), PINS[6082 + i])
    path = cohort.file(data_id + 1 + i, tag + "-" + name)
    raw = io.load(path, PINS[data_id + 1 + i])
    info = json.loads(path.read_text())
    previous = json.loads(fresh.file(6082 + i, "fit-" + name).read_text())
    if not (
        info["registration"] == cohort.REG
        and info["source"] == PINS[data_id]
        and info["name"] == name
        and info["revision"] == previous["revision"]
        and info["ordinary"] == [6, 0]
        and info["ratio"] <= 0.20001
        and info["offGap"] <= 1e-3
        and all(n > 0 and gap <= 1e-3 for n, gap in info["live"])
    ):
        raise ValueError("Inconsistent capture")
    np.testing.assert_array_equal(a[name + "_directions"], trained["directions"])
    texts = np.concatenate([a["prompts"].ravel(), ordinary.prompts().ravel()])
    _, ix = np.unique(texts, return_inverse=True)
    np.testing.assert_array_equal(ix, raw["reverse"])
    ids = ix[:144].reshape(12, 6, 2)[:, 2:].reshape(48, 2)
    logits = raw["written"]
    np.testing.assert_array_equal(raw["states"][0], raw["states"][2])
    np.testing.assert_array_equal(logits[0], logits[5])
    np.testing.assert_allclose(logits[3], raw["logits"][ids], rtol=0, atol=1e-3)
    np.testing.assert_allclose(
        raw["signals"][:, 0], a["episode"].ravel(), rtol=0, atol=1e-6
    )
    base = old.balance(raw["logits"][ids])
    direct, scale = external(trained, raw["signals"], base)
    margins = np.vstack((old.balance(logits[:3]), base, direct[0]))
    p = old.sigmoid(margins * slopes[:, None]).reshape(8, 12, 4)
    revision = old.sigmoid(old.balance(logits[[0, 4, 5]]) * slopes[0]).reshape(3, 12, 4)
    np.testing.assert_array_equal(p[0], revision[0])
    reverse = old.sigmoid(direct[1] * slopes[4:, None]).reshape(4, 12, 4)
    paired = np.stack(
        (p[[0, 4, 5, 6, 7]], np.concatenate([revision[1, None], reverse]))
    )
    metrics = ordinary.measure(*raw["general_logits"])
    np.testing.assert_array_equal(
        raw["general_logits"][0], raw["logits"][ix[144:].reshape(24, 2)]
    )
    for key, x in metrics.items():
        np.testing.assert_array_equal(x, raw["general_" + key])
    return {
        "prob": p,
        "buy": old.purchase(p),
        "revision": revision,
        "paired": paired,
        "scale": np.asarray(scale),
        "margins": margins,
        "reverseDirect": direct[1],
        "changed": (raw["states"][0] != raw["states"][1]).any(-1).any(-1),
        "ordinary": np.stack(
            [metrics[k] for k in ("count", "flipCount", "lostCount", "gainedCount")]
        ),
    }


def patterns():
    # Source is observable. Which links are corrupted is hidden from decision routines.
    separate = np.eye(4, dtype=bool)
    local_a, local_b = np.nonzero(~separate)
    source = np.concatenate([separate] * 4 + [separate[local_a]])
    corrupt = np.concatenate(
        [
            np.zeros_like(separate),
            np.ones_like(separate),
            separate,
            ~separate,
            separate[local_b],
        ]
    )
    return source, corrupt


def select(p, q, separate):
    return np.where(separate[:, None, :], -1.0, abs(p - q)).argmax(-1)


def report():
    a = io.load(fresh.DEST, PINS[6096])
    ab = io.load(old.DEST, PINS[6084])["slope"]
    rows = [forecasts(i, a, ab[i]) for i in range(2)]
    result = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    # Reproduce the clean and swapped inspection baselines on the new inputs.
    off = result["prob"][:, 3]
    conflict = prior.conflict.select(result["revision"], off[:, None])
    separate, corrupt = patterns()
    left, right = result["paired"].swapaxes(0, 1)
    p, q = [
        np.where(corrupt[:, None, :], x[:, :, None], y[:, :, None])
        for x, y in ((right, left), (left, right))
    ]
    selected = select(p, q, separate)
    if np.take_along_axis(
        separate[None, None, :, None, :], selected[..., None], -1
    ).any():
        raise ValueError("Separate source selected")
    unrestricted = prior.decisions(p, q, off[:, None, None])[:, :, 0]
    return {
        "run": 6099,
        "registration": fresh.REG,
        "sources": [PINS[n] for n in (6082, 6083, 6084, 6096, 6097, 6098)],
        "arms": ARMS,
        "readers": READERS,
        "policies": POLICIES,
        "worlds": WORLDS,
        "layout": "Frozen initial plans, conflict replication, provenance-aware versus unrestricted contrasts. Corruption is only used to construct the two input variants.",
    }, {
        **result,
        "separate": separate,
        "corrupt": corrupt,
        "p": p,
        "q": q,
        "selected": selected,
        "unrestricted": unrestricted,
        **{"conflict_" + k: v for k, v in conflict.items()},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
