"""R1687. Test a scalar explanation of agreement, without evaluation outcomes."""

import numpy as np
import rtm_trust_cause_last as last
import torch

seal = last.seal
transfer = last.study.transfer
GATE = "ec7eb24b92b82fdd3d091b2c127e5317ef12121dc3083cbdf1025d5b3059b661"
OTHER = "cabb228b0e04173aabc78a7b82432255e5f94e58972514014a2cbde4179b1180"


def summarize(delta, off, options, check=None, masks=None):
    moves = {k: last.factor(v)[1] - last.factor(off)[1] for k, v in options.items()}
    out = {}
    for name, x in (("positive", delta), ("negative", -delta)):
        report = {}
        for k, v in moves.items():
            diff = last.direction(x) != last.direction(v)
            row = {
                "directionDifferences": int(diff.sum()),
                "nonzero": int((last.direction(v) != 0).sum()),
            }
            if check is not None:
                selected = last.gate(check, v)["agree"]
                np.testing.assert_array_equal(selected, masks[k + "_agree"])
                scalar = last.gate(check, x)["agree"]
                different = selected != scalar
                row.update(
                    selected=int(selected.sum()),
                    scalar=int(scalar.sum()),
                    maskDifferences=int(different.sum()),
                    agreement=float(1 - different.mean()),
                    onlyReader=int((selected & ~scalar).sum()),
                    onlyScalar=int((scalar & ~selected).sum()),
                )
            report[k] = row
        out[name] = report
    return out


def report():
    assert seal.sha(last.PATH) == GATE and seal.sha(transfer.PATH) == OTHER
    assert (
        seal.sha(last.net.PATH) == last.LOCK
        and seal.sha(last.study.baseline.PATH) == last.POST
    )
    with np.load(last.PATH, allow_pickle=False) as f:
        check = f["delta"]
        masks = dict(zip(f["names"].tolist()[:36], f["masks"], strict=True))
    with (
        np.load(last.net.PATH, allow_pickle=False) as f,
        np.load(last.study.baseline.PATH, allow_pickle=False) as g,
    ):
        current = dict(zip(last.net.ARMS, f["joint"], strict=True))
        off = current["no_relation"]
        options = {k: current[k] for k in transfer.KINDS}
        options.update(
            dict(zip(["post_" + k for k in transfer.KINDS], g["joint"], strict=True))
        )
    h, _ = seal.panel.source.learn()
    data = seal.fixed.direct.data

    def difference(z):
        x = data.encode(z.reshape(-1, 64, 4, 2), data.freq.cumulative(h[3, 0])).reshape(
            -1, 16
        )
        return 2 * (x[:, :2] - x[:, 8:10]).sum(-1)

    delta = difference(off)
    held = seal.b.fresh.read(seal.panel.HELD)
    assert seal.digest(held) == seal.transfer.DIGEST
    x = np.array(held["held"]["x"]).reshape(-1, 16)
    np.testing.assert_allclose(
        delta, 2 * (x[:, :2] - x[:, 8:10]).sum(-1), atol=1e-12, rtol=0
    )
    a = summarize(delta, off, options, check, masks)
    with np.load(transfer.PATH, allow_pickle=False) as f:
        values = dict(zip(f["names"].tolist(), f["joint"], strict=True))
        old = values["no_relation"]
        z = {k: values[k] for k in transfer.KINDS}
    return {
        "run": 1687,
        "newTargets": 0,
        "gate": GATE,
        "transfer": OTHER,
        "rows": len(x),
        "R1044": a,
        "R1116": summarize(difference(old), old, z),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report())
