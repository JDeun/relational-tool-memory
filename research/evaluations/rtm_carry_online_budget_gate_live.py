"""R5051. Check the archived revision gate on actual Qwen writes and erasures."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_odds_predict as odds
import torch
from rtm_revision_gate import RevisionGate

short = odds.base
dual = short.dual
model = short.model
REG = "f292e291cea144b5991efcbae102d908bc0a4a7a"
LOCK = "344865cc8c11ecb719ccd3796cd157322c137e82b9619842e2757eeab553213d"
SOURCES = (
    "cad91199c353b707cf93bac0869f75f042ac7c44a2122a8ef9e689bd4f752412",
    "e205fa20c728b165ba99045712f4d269541d49a7164e59a63f231f5111622b01",
)


@torch.no_grad()
def test(reader, rows, x, w, observed, gate):
    def run(kind):
        return dual.read(reader, x, w, kind)

    live = run("internal")
    removed = run("relationOff")
    restored = run("internal")
    sub = torch.cat([x[:8], x[32:40]])
    corners = model.net.corners(model.write(sub, w))
    raw = reader.full(corners)
    direct = model.net.joint(raw) / reader.scale[False]

    def peak(diff):
        return float(diff.abs().max())

    errors = {
        "full": peak(raw - reader.logits(corners)),
        "joint": peak(direct[:, dual.SLOTS] - torch.cat([live[:8], live[32:40]])),
        "read": peak(live - observed),
        "removed": peak(removed),
        "restored": peak(live - restored),
    }

    def dist(z):
        start, end = z.tanh().reshape(32, 2, 2).unbind(1)
        return gate.probabilities(gate.features(rows, start, end), gate.weight)

    a, b, c, d = map(dist, (live, removed, restored, observed))
    errors["distribution"] = peak(a - d)
    errors["restoredDistribution"] = peak(a - c)
    assert max(errors.values()) < 1e-8 and errors["restoredDistribution"] < 1e-12
    assert peak(b - dist(torch.zeros_like(live))) < 1e-8
    return {
        "errors": errors,
        "maxChange": peak(a - b),
        "changed": int(((a - b).abs().amax(1) > 1e-6).sum()),
        "probabilities": a.tolist(),
        "ablated": b.tolist(),
    }


def report(checkpoint):
    parent = short.ROOT / "rtm-autoresearch-5049-gate-fit.json"
    assert short.sha(parent) == LOCK
    fit = json.loads(parent.read_text())
    trained = short.locks()
    reader = model.net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    results = []
    for j, archive in enumerate((short, odds)):
        src = archive.output(0)
        assert (
            short.sha(src) == SOURCES[j]
            and short.sha(short.NORMAL) == short.NORMAL_LOCK
        )
        path = short.ROOT / f"rtm-autoresearch-{5040 + 4 * j}-gate-moments.npz"
        assert short.sha(path) == fit["checks"]["items"][4 * j]["hash"]
        with np.load(src) as z, np.load(short.NORMAL) as normal, np.load(path) as data:
            np.testing.assert_array_equal(trained, z["weights"])
            common = data["common"]
            ids = np.concatenate(
                [np.flatnonzero(common[:, 3] == k)[:16] for k in (0, 1)]
            )
            assert len(ids) == 32
            ix = data["indices"][ids].ravel()
            features = short.transform(z["x"], normal)
            x = torch.from_numpy(features[ix]).reshape(-1, 2, 8)
            scores = z["scores"]
            for a, arm in enumerate(("Qwen4388", "Qwen4476")):
                fold = fit["weights"][arm]["internal"][0]
                assert fold["held"] == [0, 4]
                gate = RevisionGate()
                gate.load_state_dict(
                    {"weight": torch.tensor(fold["weights"], dtype=torch.float64)}
                )
                with np.load(short.MODELS[a].output(dual.train.SEEDS[0])) as f:
                    w = torch.from_numpy(f["w_internal"])
                observed = scores[a, 0, 0, ix]
                np.testing.assert_allclose(
                    np.tanh(observed), data["read"][2 * a, 0, 0, ix], atol=1e-12, rtol=0
                )
                record = test(
                    reader,
                    torch.from_numpy(common[ids]),
                    x,
                    w,
                    torch.from_numpy(observed),
                    gate,
                )
                print(
                    j,
                    arm,
                    record["errors"],
                    record["changed"],
                    file=sys.stderr,
                    flush=True,
                )
                results.append(
                    dict(
                        record,
                        arm=arm,
                        panel=4 * j,
                        indices=ids.tolist(),
                        weight=str(trained[a, 0]),
                    )
                )
    after = reader.base.net.ordinary()
    assert torch.equal(before, after)
    return {
        "run": 5051,
        "registration": REG,
        "fit": LOCK,
        "inputs": SOURCES,
        "model": {
            f.name: short.sha(f) for f in sorted(checkpoint.glob("*.safetensors"))
        },
        "ordinaryEqual": list(after.shape),
        "results": results,
        "bothAffected": all(
            any(r["changed"] for r in results if r["arm"] == arm)
            for arm in ("Qwen4388", "Qwen4476")
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--model", type=Path, required=True)
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(4)
    print(
        json.dumps(
            report(p.parse_args().model), indent=2, sort_keys=True, allow_nan=False
        )
    )
