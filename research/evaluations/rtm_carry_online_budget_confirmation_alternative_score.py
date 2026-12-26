"""R5570. Compare two possible confirmation outcomes at fixed information and read count."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_hidden as alt
import rtm_carry_online_budget_confirmation_read_support as prior
import torch

memory, source, REG = alt.memory, alt.source, alt.REG
hzn = prior.s.hzn
m = hzn.m
LOCK = "0185552986259a8ce5b884c2e2add8063bc8d72ac9c087bfcba31c2b91afac27"
DEST = source.ROOT / "rtm-autoresearch-5570-confirmation-alternative-score.json"


def check_binding(idx, prior_idx, match, old_idx, old_prior):
    if idx.shape != old_idx.shape or match.shape != prior_idx.shape:
        raise ValueError("Mismatched write sets")
    if (
        (idx < 0).any()
        or (idx >= len(match)).any()
        or (match < 0).any()
        or (match >= len(old_prior)).any()
    ):
        raise ValueError("Unbound rows")
    np.testing.assert_array_equal(match[idx], old_idx)
    np.testing.assert_array_equal(prior_idx, old_prior[match])


def join(alternative, original, match):
    if len(alternative) != 4 or len(original) != 5:
        raise ValueError("Need four matched views and the archived control")
    arms = [
        (x, pair[1][:, match])
        for x, pair in zip(alternative, original[:4], strict=True)
    ]
    # Restoring the old-vs-C internal pair leaves the common D-vs-C input intact.
    arms.append((original[0][0][:, match], arms[0][1]))
    if not all(x.shape == y.shape == arms[0][0].shape for x, y in arms):
        raise ValueError("Misaligned reads")
    return arms


def panel(j, z, locks, ws):
    old_idx, old_prior, factual, old_arms = m.panel(j, z, locks, ws)
    (_, (idx, origin, records)), match, actual = alt.load(j)
    check_binding(idx, origin, match, old_idx, old_prior)
    raw = memory.rotate(records)
    alternative = raw.flatten(-2)
    current = factual[1][:, match]
    assert torch.equal(memory.rotate(actual[match]).flatten(-2), current)
    for k in (slice(0, 4), slice(7, None)):
        assert torch.equal(alternative[..., k], current[..., k])
    with np.load(alt.path(j)) as f, np.load(memory.hidden.path(j)) as ref:
        assert int(f["run"]) == 5562 + j and str(f["registration"]) == REG
        assert str(f["revision"]) == memory.hidden.REVISION
        assert tuple(f["weights"]) == tuple(locks) and tuple(f["ordinary"]) == (6, 0)
        assert tuple(f["source"]) == (
            source.sha(m.mix.path(j)),
            source.sha(memory.hidden.path(j)),
        )
        assert str(f["alternative"]) == alt.LOCK and str(f["factual"]) == source.sha(
            memory.path(j)
        )
        assert f["errors"].max() < 1e-8 and f["errors"][:, 2:4].max() < 1e-10
        assert f["restoreError"].max() < 1e-8
        for key, x in (
            ("index", idx),
            ("prior", origin),
            ("records", records),
            ("match", match),
            ("probe", np.linspace(0, len(origin) - 1, 8, dtype=int)),
        ):
            np.testing.assert_array_equal(f[key], x)
        reads = torch.from_numpy(f["reads"])
        assert reads.shape == (3, 5, len(origin), 16) and torch.isfinite(reads).all()
        scale = ref["scale"]
        proj, mass = map(torch.from_numpy, (ref["projected"], ref["mass"]))
    arms = []
    for seed, w in enumerate(ws):
        writes = memory.pred.model.write(raw.reshape(-1, 2, 8), w)
        direct = memory.hidden.controls(writes, mass, proj)
        views = [
            reads[:, seed],
            *(
                d.reshape_as(alternative) * b
                for d, b in zip(direct, scale[1:], strict=True)
            ),
        ]
        arms.append(join(views, old_arms[seed], match))
    return idx, origin, (alternative, current), arms


class Study(hzn.Study):
    read_panel = staticmethod(panel)

    @staticmethod
    def validate_raw(raw, retained):
        # Common context and every non-cause coordinate of the first read must survive.
        for k in (slice(0, 10), slice(13, 22)):
            np.testing.assert_array_equal(raw[..., k], retained[..., k])
        for start in (10, 26):
            p = raw[..., start : start + 3].atanh()
            assert (p >= 0).all() and (p.sum(-1) <= 1 + 1e-12).all()


def compare(x, ref, prev, fault):
    for key in ("blocks", "guards"):
        z = np.asarray(x[key])[..., -3:]
        target = np.asarray(ref[key])[..., -3:]
        err = float(abs(z - target).max())
        assert err < 1e-12
        x["errors"][key + "R5555"] = err
    baseline = max(
        max(prev["means"]), prev["thresholdExcludingTarget"], max(ref["means"])
    )
    peak = max(baseline, max(x["means"][1:]))
    x["thresholdExcludingTarget"] = peak
    x["pass"] = bool(x["pass"] and x["means"][0] > peak)
    delta = (
        np.array(x["guards"])[..., fault, 0] - np.array(ref["guards"])[..., fault, 0]
    )
    x["faultChange"] = float(delta.mean())
    x["faultChangeByCondition"] = delta.tolist()
    x["prediction"] = [x["faultChange"] > 0, x["means"][0] > max(x["means"][1:4])]


def hashes():
    return m.hashes() | {
        "alternative-hidden.npz": [source.sha(alt.path(j)) for j in range(8)]
    }


@torch.no_grad()
def report(root):
    full = prior.s.proj.FULL
    assert source.sha(prior.DEST) == LOCK and source.sha(hzn.path(5555)) == full
    assert source.sha(alt.causes.DEST) == alt.LOCK
    old = json.loads(hzn.path(5555).read_text())
    prev = json.loads(prior.DEST.read_text())
    assert old["registration"] == hzn.REG and old["endpoint"] == Study.endpointName
    assert tuple(old["names"]) == m.NAMES and tuple(prev["names"]) == prior.NAMES
    files = hashes()
    assert {key: files[key] for key in old["files"]} == old["files"]
    results, beta, ref = m.g.evaluate(root, Study, fit=m.solve)
    assert ref["windows"] == old["windows"] == prev["windows"]
    for name, x in results.items():
        compare(x, old[name], prev[name], ref["windows"].index("fault"))
    assert files == hashes()
    return {
        "run": 5570,
        "registration": REG,
        "source": LOCK,
        "alternative": alt.LOCK,
        "baseline": full,
        "files": files,
        "names": m.NAMES,
        "views": m.VIEWS,
        "windows": ref["windows"],
        "axes": old["axes"] | {"faultChangeByCondition": "environment schedule error"},
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "penalty": m.r.base.PENALTY,
        "endpoint": Study.endpointName,
        "pass": all(x["pass"] for x in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(p.parse_args().root)
    m.r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
