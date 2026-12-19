"""Numerical replication of R5398 and five controls on the archived R5264 only."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_confirmation_choices as m
import rtm_carry_online_budget_confirmation_score as score
import torch

LOCK = "5d411d647596d1c81fffef5051e9ba187abce719c38b480a74319ddc11759a55"
r = m.r


def references():
    a = r.bounds.read(
        m.ROOT / "rtm-autoresearch-5398-stream-check-value-readout.json", LOCK
    )
    b = r.bounds.read(
        m.ROOT / "rtm-autoresearch-5394-stream-check-value-score.json", r.OLD
    )
    c = r.bounds.read(
        m.ROOT / "rtm-autoresearch-5397-stream-check-value-ignore.json", r.CHECK
    )
    assert tuple(a["methods"]) == m.NAMES[:21] and tuple(a["arms"]) == m.ARMS
    col = [60, 67, 70, 0]
    assert [b["methods"][i] for i in col] == [
        "gap/interval",
        "gap/old_prev_matched",
        "gap/old_prev_other",
        "internal/interval",
    ]
    assert c["methods"][0] == "ignore"
    return {
        k: np.concatenate(
            [
                np.array(a["blocks"][k]),
                np.array(b["blocks"][k])[..., col],
                np.array(c["blocks"][k])[..., :1],
            ],
            -1,
        )
        for k in a["blocks"]
    }


def check(sums, y, i, refs):
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    gain = np.where(y[None, None, None, :, :, None], sums[..., 1], sums[..., 0])
    actual = gain.reshape(2, 2, 2, 8, 32, 64, 26).mean((4, 5)).transpose(0, 3, 1, 2, 4)
    expected = np.array(
        [
            np.concatenate(
                [
                    refs[env + "/" + name + "/initial"][i * 4 : i * 4 + 4]
                    for env in m.risk.ENVS
                ]
            )
            for name in m.f.SCHEDULES
        ]
    )
    err = abs(actual - expected)
    print(i, "max", err.max(), "by method", err.max((0, 1, 2, 3)), flush=True)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    return err.max((0, 1, 2, 3)).tolist()


@torch.no_grad()
def run(indices):
    refs = references()
    samples = []
    errors = []
    params = m.restore()
    print("restored", flush=True)
    _, docs, labels, _, _ = m.risk.load(False)
    print("R5264 verified", flush=True)
    gemma = m.routed.prior.gemma()
    linear = m.routed.linear.inputs()
    with np.load(m.risk.transfer.QWEN) as archive:
        for i in indices:
            doc = docs[i]
            prob, _ = m.f.inputs(i, doc)
            values = m.f.duration.verify(i)
            reads = m.risk.transfer.validate_qwen(i, archive)
            writes = archive[f"writes{i}"]
            with (
                np.load(m.evidence.request.path(i)) as p,
                np.load(m.evidence.source.path(5336 + i)) as z,
            ):
                weights = m.evidence.allocate(
                    p["probability"], doc["steps"][:, 5], (5336 + i) * 100 + 1
                )
                logs = z["logRatio"]
            sums, _, _ = m.calculate(
                i,
                doc,
                values,
                prob,
                writes,
                reads,
                linear[i, 1],
                [x[i] for x in gemma],
                weights,
                logs,
                params,
            )
            errors.append(check(sums, labels[i][0], i, refs))
            samples.append(score.reduce_panel(sums, *labels[i]))
    if tuple(indices) != (0, 1, 2, 3):
        return
    out = score.summarize(samples)
    old = r.bounds.read(
        m.ROOT / "rtm-autoresearch-5398-stream-check-value-readout.json", LOCK
    )
    windows = np.stack(
        [
            [old["gains"][e + "/" + s + "/initial"] for s in score.SCHEDULES]
            for e in score.ENVS
        ]
    ).transpose(0, 2, 1, 3, 4, 5)
    delta = abs(np.array(out["guards"])[..., :21] - windows)
    assert delta.max() < 1e-12
    for j, name in enumerate(score.ARMS):
        assert out["harm"][j][:21] == old["losses"][name]
        assert abs(out["means"][j][0] - old["comparison"][name][0]) < 1e-12
    record = {
        "run": 5471,
        "replayOnly": 5264,
        "methods": m.NAMES,
        "maxBlockError": errors,
        "maxGuardError": float(delta.max()),
        "references": [LOCK, r.OLD, r.CHECK],
        "arms": m.ARMS,
        "harms": out["harm"],
        "means": out["means"],
        "comparisons": score.CONTRASTS,
        "intervalCount": int(np.prod(np.shape(out["intervals"])[:-1])),
        "critical": out["critical"],
        "positivePrimary": out["positivePrimary"],
        "pass": out["pass"],
    }
    dest = m.ROOT / "rtm-autoresearch-5471-confirmation-replay.json"
    if not dest.exists():
        with dest.open("x") as fp:
            print(
                json.dumps(record, sort_keys=True, allow_nan=False, indent=2), file=fp
            )
    assert json.loads(dest.read_text()) == json.loads(json.dumps(record))
    print(dest.name, m.f.pred.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("panels", type=int, nargs="+", choices=range(4))
    torch.set_num_threads(1)
    run(parser.parse_args().panels)
