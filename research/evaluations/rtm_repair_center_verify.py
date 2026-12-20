"""R6291. Independent checks of transfer, retraction and two-output scores."""

import json

import numpy as np
import rtm_repair_center_score as score
import rtm_repair_stream_check as reference
from rtm_repair_stream_verify import close, recurrent

policy = score.policy
data = policy.data
io = data.io
PINS = policy.PINS
equal = np.testing.assert_array_equal


def edit(trace, b):
    # Replace the latest observed output change by the change in the opposite
    # operation, then restore the actual prior receipt, leaving forecasts alone.
    edited = {**trace, "test_after": trace["test_after"].copy()}
    states = []
    table = {tuple(row): i for i, row in enumerate(b["test"])}
    if len(table) != 64:
        raise ValueError("Incomplete histories")
    for stage in range(3):
        if stage == 1:
            edited["test_after"][:, -1] ^= 1
        if stage == 2:
            edited["test_after"][:, -1] = trace["test_after"][:, -1]
        observed = data.stream.recover(edited, "test_")
        ix = np.array([table[tuple(row)] for row in observed])
        equal(ix, np.tile(np.arange(64) ^ (stage == 1), 3))
        for seed in range(2):
            forecast = recurrent(b, seed, observed)
            close(forecast[:, -1], b["probability"][seed, 0, ix], 1e-6)
        states.append(ix[:64])
    return states


def check_source(name, i):
    reports = []
    for n in (6255 + i, 6263 + i, 6272 + i, 6284 + i, 6287 + i):
        (path,) = io.ROOT.glob(f"rtm-autoresearch-{n}-prefix-repair-*.json")
        io.load(path, PINS[n])
        m = json.loads(path.read_text())
        if m["name"] != name:
            raise ValueError("Wrong backbone")
        reports.append(m)
    if len({m["revision"] for m in reports}) != 1:
        raise ValueError("Model drift")
    for m in (reports[0], reports[2]):
        for k in ("tokenIds", "prefix", "softcap"):
            equal(m["question"][k], reports[3]["question"][k])


def model_checks(i, name, a, c, trust, x, y):
    check_source(name, i)
    v = io.load(data.file(6287 + i, "apply-" + name), PINS[6287 + i])
    raw = io.load(data.file(6284 + i, name), PINS[6284 + i])
    scale = c[name + "_scale"]
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Bad scale")
    equal(c[name + "_sign"], np.tile(1 - 2 * y["cases"], (6, 1, 1)))
    old = c[name + "_residual"].astype(float).mean((1, 2))
    delta = (old[:, 1] - old[:, 0])[a["family"]] * 0.5
    shift = np.stack([delta, -delta], axis=1)

    def length(z):
        return np.linalg.norm(z, axis=-1)

    base = raw["residual"].astype(float).reshape(48, 2, -1)
    cap = 0.1 * length(base)
    shift *= np.minimum(1, cap / np.maximum(length(shift), 1e-9))[..., None]
    close(shift, v["shift"], 1e-4)
    if (length(v["shift"]) > cap + 1e-4).any():
        raise ValueError("Shift too large")
    past = io.load(data.stream.file(6272 + i, name), PINS[6272 + i])
    ordinary = past["logits"][-48:].reshape(24, 2, 2)
    close(v["ordinary"], ordinary, 0.001)
    equal(v["ordinary"].argmax(-1), ordinary.argmax(-1))
    equal(v["base"][:, 0][0], v["base"][:, 0][1])
    for s in range(2):
        close(v["base"][s, 1], raw["logits"].reshape(48, 2, 2), 0.001)
    # An arbitrary row shuffle must move every prediction with its input.
    order = np.random.default_rng(629101).permutation(48)
    raw2 = {k: r.reshape(48, 2, r.shape[-1])[order] for k, r in raw.items()}
    applied = {k: v[k][:, :, order] for k in ("base", "logits")}
    scores, sem, feat = policy.predict(
        name, a["family"][order], c, raw2, applied, trust
    )
    close(scores, x["scores"][i][:, :, order])
    close(sem, x["semantic"][i][:, :, order])
    close(feat, x["features"][i][order])
    # Check the signed change for both writes without reusing the margin helper.
    diff = v["logits"] - v["base"][:, :, :, None, None, :, :]
    sign = np.array([[1, -1], [-1, 1]])
    close((diff * sign).sum((-2, -1)) / 2, x["scores"][i, :, :2])
    for j in (3, 4, 5, 6, 7):
        w = np.stack([trust, 1 - trust], axis=-1)
        by_history = w @ (1 - 2 * y["cases"]).T
        close(
            x["scores"][i, :, j],
            x["semantic"][i, :, j, :, None, None]
            * by_history.transpose(0, 2, 1)[:, None],
        )


def main():
    saved = []
    for n, m in ((6283, data), (6286, policy.cal), (6289, policy), (6290, score)):
        record = io.load(m.DEST, PINS[n])
        fresh = m.report()[1]
        if fresh.keys() != record.keys():
            raise ValueError("Missing field")
        for key, v in record.items():
            if v.dtype.kind == "f":
                close(fresh[key], v)
            else:
                equal(fresh[key], v)
        saved.append(record)
    a, c, x, y = saved
    b = io.load(policy.train.DEST, PINS[6274])
    trace = io.load(data.stream.DEST, PINS[6271])
    for i, name in enumerate(policy.cal.policy.NAMES):
        model_checks(i, name, a, c, b["probability"][:, 0], x, y)
    choices = x["choice"]
    equal(choices, x["scores"] < 0)
    law = reference.mass(b["test"])
    close(law, y["law"])
    for j in range(2):
        other = y["cases"][:, 1 - j]
        equal(y["valid"][:, j], np.tile(other[:, None] == other, (6, 1, 1)))
    ref = reference.expected(y["topic"], y["cases"], choices, law)
    close(ref, y["success"])
    correct = (x["semantic"] < 0) == y["topic"]
    equal(correct.sum(-1), y["hits"])
    close(ref.mean((3, 4, 5)), y["pooled"])
    for i, s in np.ndindex(2, 2):
        means = ref[i, s].mean((1, 2, 3))
        local = np.stack(
            [ref[i, s][:, a["family"] == f].mean((1, 2, 3)) for f in range(6)]
        )
        close(local.T, y["tools"][i, s])
        hits = correct[i, s].sum(-1)
        passed = (
            hits[0] >= hits[1] + 2
            and means[0] >= means[1] + 0.01
            and np.all(local[:, 0] >= local[:, 1] - 0.03)
        )
        distinct = (
            passed
            and means[0] >= means[2] + 0.03
            and means[0] >= means[3:].max() + 0.01
            and np.all(local[:, 0, None] >= local[:, 3:] - 0.02)
        )
        equal(y["passed"][i, s], passed)
        equal(y["distinct"][i, s], distinct)
    states = edit(trace, b)
    scores = x["scores"][:, :, 0]
    equal(scores[..., states[0]], scores[..., states[2]])
    replay = np.stack([scores[..., ix] < 0 for ix in states])
    expected = reference.expected(y["topic"], y["cases"], replay, law)
    close(expected[0], ref[:, :, 0])
    equal(expected[0], expected[2])
    print(
        "Decisions",
        choices.size,
        "passed",
        y["passed"].sum(),
        "distinct",
        y["distinct"].sum(),
    )
    print("Changed choices", (replay[0] != replay[1]).sum((-3, -2, -1)))
    print("Original, edited and corrected", expected.mean((-3, -2, -1)))


if __name__ == "__main__":
    main()
