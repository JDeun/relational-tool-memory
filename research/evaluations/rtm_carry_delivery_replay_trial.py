"""R2004. Restore the 24 matched decisions before opening development outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_replay_policy as train
import rtm_carry_delivery_withdrawal_trial as prior
import torch

sha = train.sha
SEAL = train.source.PATH.with_name("rtm-autoresearch-2003-replay-commitment.json")
REFERENCE = SEAL.with_name("rtm-autoresearch-1998-withdrawal-trial.json")
KEY = "7c2c33b9b0ca23923eca2b5fd2fcf3d9f62cac1c21c6c9d92dbdcc6c83e88d02"
NAMES = tuple(f"{a}_{k}" for a in train.ARMS for k in train.KINDS) + ("keep",)
MAIN = NAMES.index("replay_soft_internal")
ORDER = [MAIN] + [i for i in range(len(NAMES)) if i != MAIN]


def decode(p, slots, choice):
    assert choice.min() >= 0 and choice.max() <= 2
    values = np.take_along_axis(p[None], choice[..., None], axis=-1)[..., 0]
    loc = np.concatenate([np.zeros_like(slots[..., :1]), slots], axis=-1)
    selected = np.take_along_axis(loc[None], choice[..., None], axis=-1)[..., 0]
    np.testing.assert_array_equal(choice != 0, selected != 0)
    np.testing.assert_array_equal(choice != 0, values != p[None, ..., 0])
    return values, selected


def arm(name):
    assert name in train.ARMS
    path = train.data.PATH if name.startswith("withdraw") else train.source.PATH
    with np.load(path, allow_pickle=False) as f:
        p = f["test_prob"]
        loc = f["test_sel"]
        np.testing.assert_array_equal(f["test_paths"], train.data.sample(384, 199602))
        np.testing.assert_array_equal(p[..., 1:] - p[..., :1], f["test_x"][..., 1, 1])
    if name == train.ARMS[0]:
        ref, v, c = prior.load(train.BASELINE)
        np.testing.assert_array_equal(ref, p)
        choice = c[:-1]
    else:
        with np.load(train.output(name), allow_pickle=False) as f:
            train.check(f, name, torch.from_numpy(p))
            choice = f["choice"]
    pred, selected = decode(p, loc, choice)
    if name == train.ARMS[0]:
        np.testing.assert_array_equal(pred, v[:-1])
    return pred, selected, p[..., 0]


def restore():
    assert sha(REFERENCE) == KEY
    assert (
        sha(train.data.PATH) == train.prior.LOCK
        and sha(train.source.PATH) == train.LOCK
    )
    files = [
        REFERENCE,
        train.data.PATH,
        train.source.PATH,
        train.prior.PATH,
        train.prior.TIMES,
    ]
    for name in train.ARMS[1:]:
        files.extend([train.output(name), train.output(name, "json")])
    files.extend(
        Path(m.__file__) for m in (train, train.source, prior, train.data, train.prior)
    )
    files.append(Path(__file__))
    files.append(Path(__file__).with_name("rtm_carry_delivery_replay_difference.py"))
    pred, actions, base = zip(*(arm(a) for a in train.ARMS), strict=True)
    for v in base[1:]:
        np.testing.assert_array_equal(base[0], v)
    values = np.concatenate([*pred, base[0][None]])
    sel = np.concatenate([*actions, np.zeros_like(actions[0][:1])])
    assert values.shape == sel.shape == (25, 384, 9, 64)
    assert np.isfinite(values).all() and 0 <= values.min() <= values.max() <= 1
    digest = hashlib.sha256(values.astype("<f8", copy=False).tobytes())
    digest.update(sel.astype("u1").tobytes())
    doc = {
        "run": 2003,
        "files": {p.name: sha(p) for p in files},
        "names": list(NAMES),
        "main": NAMES[MAIN],
        "digest": digest.hexdigest(),
    }
    return doc, values, sel


def verified(lock):
    assert sha(SEAL) == lock
    doc, values, sel = restore()
    assert json.loads(SEAL.read_text()) == doc
    return values, sel


def evidence():
    _, _, matched, y, phase, novel = prior.trial.prior.prev.source.direct.load()
    assert y.shape == (3, 128, 64) and np.isin(y, [0, 1]).all()
    assert (
        sha(train.data.run.PATH)
        == "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
    )
    with np.load(train.data.run.PATH, allow_pickle=False) as f:
        masks = prior.trial.masks({"steps": f["steps"]}, matched, phase, novel)
    masks["unmatched"] = np.broadcast_to(~matched[..., None], y.shape)
    return y.reshape(384, 1, 64), masks


def average(a, w):
    return np.einsum("i,ahit->aht", w, a, optimize=True).reshape(len(a), 3, 128, 64)


def score(risk, raw, masks, draws):
    # Reuse R1998's registered gates, placing the primary first and keep last.
    with patch.object(prior, "NAMES", tuple(NAMES[i] for i in ORDER)):
        return prior.grade(risk[ORDER], raw[ORDER], masks, draws)


def report(lock):
    pred, sel = verified(lock)
    y, masks = evidence()
    loss = (pred - y) ** 2
    del pred
    ref = json.loads(REFERENCE.read_text())
    draws = prior.paired.draws()
    cases = {}
    costs = {}
    for k, w in prior.WEIGHTS.items():
        a = costs[k] = average(loss, w)
        rates = average((sel != 0).astype(float), w)
        before = ref["cases"][k]
        for t, r in (("brier", a), ("rate", rates)):
            np.testing.assert_allclose(
                r[[*range(6), -1]].mean((1, 2, 3)),
                [before[t][kind] for kind in prior.NAMES],
                rtol=0,
                atol=1e-12,
            )
        cases[k] = {
            "brier": dict(zip(NAMES, a.mean((1, 2, 3)).tolist(), strict=True)),
            "rate": dict(zip(NAMES, rates.mean((1, 2, 3)).tolist(), strict=True)),
            "gain": {
                name: prior.paired.estimate(a[i] - a[MAIN], draws, masks["all"])
                for i, name in enumerate(NAMES)
                if i != MAIN
            },
        }
    mix = costs["mixture"]
    np.testing.assert_allclose(
        mix, 0.5 * (costs["original"] + costs["equal"]), rtol=0, atol=1e-12
    )
    panels = [
        score(
            mix[:, j],
            costs["original"][:, j],
            {k: v[j] for k, v in masks.items()},
            draws[:, j * 128 : (j + 1) * 128],
        )
        for j in range(3)
    ]
    for r in panels:
        assert len(r["gains"]) == 24 and NAMES[MAIN] not in r["gains"]
    return {
        "run": 2004,
        "source": lock,
        "main": NAMES[MAIN],
        "histories": 384,
        "pathsPerHistory": 9,
        "development": True,
        "newTargets": 0,
        "cases": cases,
        "panels": panels,
        "pass": all(v["pass"] for v in panels),
        "predictionMet": cases["mixture"]["gain"]["replay_y_internal"]["mean"] > 0
        and min(v["gains"]["keep"]["mean"] for v in panels) < 0.0005,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", action="store_true")
    group.add_argument("--verify")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.seal:
        doc, _, _ = restore()
        if not SEAL.exists():
            with SEAL.open("x") as f:
                json.dump(doc, f, indent=2, sort_keys=True)
                f.write("\n")
        assert json.loads(SEAL.read_text()) == doc
        print(sha(SEAL), doc["digest"])
    else:
        print(
            json.dumps(report(args.verify), allow_nan=False, sort_keys=True, indent=2)
        )
