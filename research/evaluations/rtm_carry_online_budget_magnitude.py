"""R5029–5036. A live bit compares cause revision to outcome revision."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_causal_actions as base

s = base.s
t = base.t
REG = "dc7efb56c86271e73d8174ec47fb504966425999"
LOCK = "026a10062f807fc2555cc9542f4e934dcb61bbf054d38c872170d49746f1bafa"
GROUPS = tuple(f"{name}/{g}" for name in ("other", "cause") for g in s.GROUPS)


def path(n, folder=t.ROOT):
    return t.path(f"{5029 + n}-magnitude.npz", folder)


def gate(a, ba, ab):
    return abs(ba - a) > abs(ab - a) + 1e-10


def split(doc, sched):
    steps = doc["steps"]
    due = steps[:, 5] + 2
    p = doc["one"][sched]
    ba, ab = doc["ba"][sched], doc["ab"][sched]
    live = np.arange(64) >= due[:, None, None]
    output = live & gate(p, ba, ab)
    for k in range(64):
        active = due <= k
        np.testing.assert_array_equal(
            output[active, :, k],
            gate(p[active, :, k], ba[active, :, k], ab[active, :, k]),
        )
    assert not np.where(live, False, output).any()
    n, err = s.head.protocol.duration.factor.panel.prefix.audit(
        output[..., None].astype(float), steps, doc["flips"]
    )
    assert n > 0 and err == 0
    return output, err


def collect(i, doc, y, masks, ref, folder, held=False):
    n = i + 4 * int(held)
    dest = path(n, folder)
    assert not dest.exists()
    source = s.transfer.duration.path(i) if held else s.head.protocol.duration.path(i)
    assert t.sha(source) == ref["hash"]
    with np.load(source) as z:
        values = z["values"]
    reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
    with np.load(s.path(n)) as z:
        assert str(z["duration"]) == ref["hash"]
        keys = z["keys"].tolist()
        original = z["b"]
    b, c, actual, prefix, projection, error = base.matrices(
        doc, y, masks, values, reply, keys, original, split
    )
    with np.load(base.path(n)) as z:
        assert z["keys"].tolist() == keys and str(z["source"]) == t.sha(s.path(n))
        np.testing.assert_array_equal(actual, z["actual"])
        restore = max(
            float(abs(arr[:, :8] + arr[:, 8:] - z[k]).max())
            for k, arr in (("b", b), ("c", c))
        )
    assert restore < 1e-14 and b.shape == (2, 16, 24, 3, 8, 4, 6)
    assert c[:, :8].max() > 0 and c[:, 8:].max() > 0
    np.savez_compressed(
        dest,
        run=5029 + n,
        registration=REG,
        source=t.sha(base.path(n)),
        actions=base.ACTIONS,
        groups=GROUPS,
        keys=keys,
        arms=t.ARMS,
        modes=t.MODES,
        methods=t.METHODS,
        b=b,
        c=c,
        actual=actual,
        prefix=prefix,
        projection=projection,
        error=error,
        restore=restore,
    )
    print(n, t.sha(dest), projection, error, prefix, restore, flush=True)


def build(folder):
    assert t.sha(t.path("5028-causal-ceiling.json")) == LOCK
    prev = json.loads(t.path("5028-causal-ceiling.json").read_text())
    assert prev["files"] == [t.sha(base.path(n)) for n in range(8)]
    assert t.sha(t.path("5017-paired-guards.json")) == base.prev.LOCK
    ref = json.loads(t.path("5017-paired-guards.json").read_text())
    with patch.object(s.origin, "collect", collect):
        s.origin.build(folder)
    docs, labels = s.transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        collect(i, doc, y, masks, s.transfer.duration.check(i, t.ROOT), folder, True)
    rows = []
    for n in range(8):
        with np.load(path(n, folder)) as z:
            rows.append(z["actual"][:, 4 + int(n >= 4)])
    err = float(
        abs(np.stack(rows).reshape(2, 4, 24).mean(1).ravel() - ref["fixed"]).max()
    )
    assert err < 1e-14
    print("fixed", err, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    if not __debug__:
        p.error("Assertions required")
    s.head.torch.set_num_threads(1)
    np.testing.assert_array_equal(
        gate(0.5, np.array([0.7, 0.6, 0.6 + 1e-11, 0.35]), 0.4),
        [True, False, False, True],
    )
    build(p.parse_args().folder)
