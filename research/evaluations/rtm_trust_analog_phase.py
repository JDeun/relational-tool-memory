"""R1841. Separate held tool utility from alignment with the controlled latent state."""

import json
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_tilt as tilt
import torch

grade, mem = tilt.causes.grade, tilt.mem
prior = grade.prior
LOCK = "a75473f753c8ead5b284299c551d5f1717e54114011be800e68582a7aa34fe95"
REF = "3f2dcbf0ace1f2efc71cc29570ffb5ae2cb43b0b6dd19093f816d237e214af12"


def phases():
    # Capture the phase returned by each verified decoder, without bypassing
    # the corresponding receipt, attempt-order, source and signature checks.
    captured = []

    def collect(fn):
        def decode(*args):
            result = fn(*args)
            captured.append(result)
            return result

        return decode

    with ExitStack() as stack:
        for module in (grade.source.old, grade.source.new, prior.test):
            stack.enter_context(patch.object(module, "decode", collect(module.decode)))
        with np.load(mem.data.PATH, allow_pickle=False) as f:
            for key, _, _, y, valid, _ in prior.pools():
                assert len(captured) == 8
                raw, stage = map(np.concatenate, zip(*captured, strict=True))
                captured.clear()
                if key == "fresh":
                    with np.load(
                        mem.study.frozen.panel.PATH, allow_pickle=False
                    ) as fresh:
                        steps = mem.data.extract(
                            fresh["latest"], fresh["joint"], fresh["weight"]
                        )[0]
                else:
                    steps = f[key + "Steps"]
                np.testing.assert_array_equal(y, np.take_along_axis(raw, steps, axis=1))
                assert stage.shape == (256, 64) and np.isin(stage, range(5)).all()
                yield key, y, valid, np.take_along_axis(stage, steps, axis=1)


def estimate(j, s, e, y, phase, pi):
    w = tilt.factors(torch.from_numpy(s)).numpy()
    joint = tilt.causes.tilt(j, w[:, None])[0]
    c = joint.sum(-1)
    t = joint[..., 1].sum(-1)
    target = np.eye(4)[phase.clip(max=3).ravel()]
    cause = ((c - target) ** 2).sum(-1)
    outcome = (t - y.ravel()) ** 2

    def mean(a):
        delivered = (1 - e) * a[:, 0] + e * a[:, 1]
        return pi * delivered[0] + (1 - pi) * delivered[1:].mean(0)

    return (
        mean(cause).reshape(256, 7),
        mean(outcome).reshape(256, 7),
        mean(c).reshape(256, 7, 4),
    )


def panel(results, phase, sel, ref, counts):
    _, _, main = results["tilt_internal_after"]
    assert main.shape == (256, 7, 4)
    primary = results["tilt_internal_after"][0]
    out = {}
    for k, (cost, tool, p) in results.items():
        assert abs(tool[sel].mean() - ref[k]["brier"]) < 1e-12
        gain = grade.source.grade.compare((cost - primary).mean(1)[sel], counts)
        del gain["better"]
        detail = {}
        for t in range(5):
            take = (phase == t) & sel[:, None]
            detail[str(t)] = {
                "n": int(take.sum()),
                "cause": float(cost[take].mean()) if take.any() else None,
                "tool": float(tool[take].mean()) if take.any() else None,
                "prob": p[take].mean(0).tolist() if take.any() else None,
            }
        out[k] = gain | {"cause": float(cost[sel].mean()), "byStage": detail}
    return out


def evaluate():
    path = mem.data.root / "rtm-autoresearch-1840-tilt.json"
    assert mem.data.seal.sha(tilt.PATH) == LOCK and mem.data.seal.sha(path) == REF
    ref = json.loads(path.read_text())["panels"]
    rows, _ = mem.inputs()
    counts = grade.source.grade.score.draws()
    panels = {k: {} for k in ref}
    with np.load(tilt.PATH, allow_pickle=False) as f:
        for key, y, valid, stage in phases():
            scores = f[key]
            for e in grade.RATES:
                j, _ = tilt.causes.joint(rows[key], e)
                for tag, pi in (("mixture", 0.5), ("clean", 1.0), ("corrupted", 0.0)):
                    states = {
                        "weight": np.zeros_like(scores[0, 0]),
                        "tilt_internal_before": scores[0, 0],
                    }
                    states.update(
                        {
                            "tilt_" + arm + "_after": v[1]
                            for arm, v in zip(tilt.ARMS, scores, strict=True)
                        }
                    )
                    results = {
                        k: estimate(j, s, e, y, stage, pi) for k, s in states.items()
                    }
                    for i, phase in enumerate(("usual", "shifted")):
                        name = key + "_" + phase
                        active = np.arange(256) // 128 == i
                        view = panels[tag].setdefault(name, {}).setdefault(str(e), {})
                        for label, mask in (("matched", valid), ("mismatch", ~valid)):
                            sel = active & mask
                            assert sel.sum() == 64
                            view[label] = panel(
                                results,
                                stage,
                                sel,
                                ref[tag][name][str(e)][label],
                                counts,
                            )
    return {
        "run": 1841,
        "source": LOCK,
        "reference": REF,
        "development": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
