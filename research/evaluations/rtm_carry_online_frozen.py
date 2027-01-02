"""R2113. Combine the published MLP, centered adapter, and two original readouts."""

import sys

import numpy as np
import rtm_carry_online_conditional as conditional
import rtm_carry_online_inputs as inputs
import rtm_carry_online_read as read
import torch

model = read.model
sha = read.sha
PATH = read.INPUT.with_name("rtm-autoresearch-2113-online-frozen.npz")
TRAIN = read.INPUT.with_name("rtm-autoresearch-2095-train-read.npz")
TRAIN_LOCK = "a94017baa217e2e773b35aa986edf99291531ba229d5cc7b4556694d7b8a4e2e"
AUX = ("small", "small4", "large", "large4")
METHODS = ("internal", "latest", "off")
NAMES = (*conditional.NAMES, "ordinal", *(f"{a}_{b}" for a in AUX for b in METHODS))


def validate_readout(doc, lock, big):
    assert str(doc["source"]) == lock and str(doc["weights"]) == read.large.WEIGHTS
    assert bool(doc["large"]) == big and float(doc["scale"]) > 0
    assert tuple(doc["names"]) == read.COMMON
    np.testing.assert_array_equal(doc["ordinary"], [6, 0])
    pairs = [("scores", "checks", 2)]
    if big:
        assert str(doc["revision"]) == read.large.size.REVISION
    else:
        pairs.append(("extraScores", "extraChecks", 6))
        assert (
            str(doc["extra"]) == read.CONDITIONAL
            and tuple(doc["extraNames"]) == read.EXTRA
        )
    for field, check, n in pairs:
        assert doc[check].shape == (6,) and abs(doc[check]).max() < 1e-8
        z = doc[field]
        assert z.shape == (n, 256, 9, 8) and np.isfinite(z).all()
        assert abs(z[-1]).max() < 1e-10


def assemble(data, extra, raw, big, base, avg, ordinal):
    m, h, p, t = (torch.from_numpy(data[k]) for k in ("mass", "hit", "keep", "steps"))
    args = (m, h, p, t)
    rows = [model.project(4 * z, *args, persistent=base) for z in extra]
    rows.extend(
        [
            model.project(4 * extra[0], *args, latest=True, persistent=base),
            model.project(4 * avg.expand_as(base), *args, persistent=base),
            model.project(base, *args),
            p,
            torch.from_numpy(data["exact"]),
            model.project(ordinal.expand_as(base), *args),
        ]
    )
    torch.testing.assert_close(rows[5], rows[8], atol=1e-12, rtol=0)
    for scores in (raw, big):
        for factor in (1, 4):
            s, off = factor * scores
            rows.extend(
                [
                    model.project(s, *args),
                    model.project(s, *args, latest=True),
                    model.project(off, *args),
                ]
            )
            torch.testing.assert_close(rows[-1], p, atol=1e-10, rtol=0)
    pred = torch.stack(rows).numpy()
    assert pred.shape == (len(NAMES), *p.shape)
    assert np.isfinite(pred).all() and -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
    for i, times in enumerate(data["steps"]):
        for j, end in enumerate([*times, 64]):
            start = times[j - 1] if j else 0
            _, idx, inv = np.unique(
                data["flips"][i] % (1 << j), return_index=True, return_inverse=True
            )
            q = pred[:, i, :, start:end]
            np.testing.assert_allclose(q, q[:, idx][:, inv], rtol=0, atol=1e-10)
    return pred


def prepare(small_lock, large_lock):
    assert sha(read.SMALL) == small_lock and sha(read.LARGE) == large_lock
    assert sha(TRAIN) == TRAIN_LOCK and sha(read.COND) == read.CONDITIONAL
    assert sha(model.WEIGHTS) == read.large.WEIGHTS
    lock = sha(read.INPUT)
    with np.load(read.INPUT) as f:
        data = {k: f[k] for k in f.files}
    inputs.verify(data)
    with np.load(TRAIN) as f:
        assert str(f["weights"]) == read.large.WEIGHTS
        ordinal = conditional.bias.means(torch.from_numpy(f["scores"]))[1]
    with (
        np.load(read.SMALL) as a,
        np.load(read.LARGE) as b,
        np.load(read.COND) as w,
        np.load(model.WEIGHTS) as old,
    ):
        validate_readout(a, lock, False)
        validate_readout(b, lock, True)
        assert float(a["scale"]) == float(w["scale"]) == float(old["scale"])
        x = torch.from_numpy(data["x"])
        base = model.read(
            None, x.reshape(-1, 2, 8), torch.from_numpy(old["mlp"]), "mlp"
        ).reshape(256, 9, 8)
        avg = torch.from_numpy(w["avg"])
        torch.testing.assert_close(
            avg,
            conditional.bias.means(torch.from_numpy(w["trainScores"]))[1],
            rtol=0,
            atol=1e-12,
        )
        pred = assemble(
            data,
            torch.from_numpy(a["extraScores"]),
            torch.from_numpy(a["scores"]),
            torch.from_numpy(b["scores"]),
            base,
            avg,
            ordinal,
        )
    return {
        "forecast": pred,
        "names": np.array(NAMES),
        "source": np.array(lock),
        "small": np.array(small_lock),
        "large": np.array(large_lock),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(*sys.argv[1:]))
