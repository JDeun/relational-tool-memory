"""R8680. Verify delayed release, frozen rechecks, day decisions and paired scores."""

import numpy as np
import rtm_repair_memodaylag_data as data
import rtm_repair_memodaylag_policy as policy
from rtm_repair_memodaylag_grade import recount
from rtm_repair_memodaylag_math import track
from rtm_repair_memodaylag_recount import confirm
from rtm_repair_memodaylag_service import generate


def _prefixes(x, public, hid):
    """Perturb each audit suffix and replay the deployed selection path."""
    count, damaged, audit = public["count"], hid["damaged"], hid["audit"]
    delayed = np.full((2, 128, 64, 2), -1, dtype=np.int64)
    for t in range(62):
        idx = (slice(None), np.arange(128), t, audit[:, t])
        delayed[:, :, t + 2, 0] = count[idx]
        delayed[:, :, t + 2, 1] = damaged[idx]
    np.testing.assert_array_equal(delayed, x["delayed"])
    # Changing damage at j and later must not change any choice through j+1.
    # Change the corresponding public receipts as well as the audit stream.
    other = public["offers"].sum(-1) - public["receipt"]
    for j in range(64):
        wrong = damaged.copy()
        wrong[:, :, j:] ^= True
        altered = public["receipt"].copy()
        altered[:, :, j:] = other[:, :, j:]
        feedback = policy.release(count, wrong, audit)
        stop = j + 2
        np.testing.assert_array_equal(feedback[:, :, :stop], delayed[:, :, :stop])
        replay = policy.select({**public, "receipt": altered}, feedback)
        for key in ("posterior", "window"):
            np.testing.assert_array_equal(replay[key][..., :stop], x[key][..., :stop])
        np.testing.assert_array_equal(
            replay["mask"][..., :stop, :], x["mask"][..., :stop, :]
        )
    return (delayed[..., 0] >= 0).sum(axis=(1, 2))


def _top_two(scores):
    # Repeated argmax picks the earliest arrival at each tie.
    flat = scores.reshape(-1, 8).copy()
    rows = np.arange(len(flat))
    mask = np.zeros_like(flat, dtype=bool)
    for _ in range(2):
        chosen = flat.argmax(1)
        mask[rows, chosen] = True
        flat[rows, chosen] = -np.inf
    return mask.reshape(scores.shape)


def _masks(public, posterior, window, state):
    table = []
    for k in range(17):
        high = 9**k * 11 ** (16 - k)
        low = 19 ** (16 - k)
        table.append(0.05 + 0.4 * (high / (high + low)))
    u = np.asarray(table)[public["count"]]
    change = public["prior"] ^ public["current"]
    weight = np.where(change[..., 0] == change[..., 1], 1.0, 0.1)

    def risk(p):
        return u + p[..., None] * (0.5 - 2 * u)

    def choose(q):
        return _top_two((q - 0.2) * weight)

    online = risk(posterior)
    random = np.random.default_rng(867702).random((128, 64, 8))
    return np.stack(
        [
            choose(online),
            choose(u),
            choose(risk(window)),
            np.broadcast_to(_top_two(random), u.shape),
            _top_two(online),
            np.zeros_like(u, dtype=bool),
            choose(risk(state)),
        ]
    )


def _days(public, feature, offers):
    rule = data.prior.permutation()[public["prompt"]] % 4
    carrier, warehouse = np.moveaxis(public[feature], -1, 0)
    original = np.choose(
        rule, (carrier == 0, carrier == 1, warehouse == 0, warehouse == 1)
    )
    pair = public[offers]
    return np.where(original, pair[..., 0], pair[..., 1])


def _gates(check):
    delta = check["delta"]
    lower = check["interval"][..., 0]
    stable = lower[:, 0, 0] > -0.01
    reversed_gain = (delta[:, 1, 2] >= 0.02) & (lower[:, 1, 2] > 0)
    recovery = lower[:, 1, 5] > -0.01
    wins = (delta[:, :, 0] >= 0.02) & (lower[:, :, 0] > 0)
    return stable & reversed_gain & recovery, wins[..., 6:].all(axis=(1, 2))


def report():
    public, hid = generate(data.SEED)
    x, lock, score = (data.read(n) for n in (8677, 8678, 8679))
    for key, value in public.items():
        np.testing.assert_array_equal(x[key], value, err_msg=key)
    prompt = public["prompt"]
    expected = np.repeat(np.arange(256), 2)
    np.testing.assert_array_equal(
        np.sort(prompt.reshape(2, 128, 512), axis=-1),
        np.broadcast_to(expected, (2, 128, 512)),
    )
    np.testing.assert_array_equal(prompt[0], prompt[1])
    correct = _days(public, "prior", "offers")
    np.testing.assert_array_equal(correct, hid["correct"])
    other = public["offers"].sum(-1) - correct
    np.testing.assert_array_equal(
        public["receipt"], np.where(hid["damaged"], other, correct)
    )
    audits = _prefixes(x, public, hid)
    posterior, window = track(public["count"], hid["damaged"], hid["audit"])
    for key, value in (("posterior", posterior), ("window", window)):
        np.testing.assert_allclose(x[key], value, rtol=0, atol=1e-12)
    state = np.zeros_like(posterior, dtype=bool)
    for stream, (start, end) in enumerate(zip(hid["start"], hid["end"], strict=True)):
        state[1, stream, start:end] = True
    brier = np.stack([np.square(p - state).mean((1, 2)) for p in (posterior, window)])
    np.testing.assert_allclose(score["brier"], brier, rtol=0, atol=1e-12)

    mask = _masks(public, posterior, window, state)
    np.testing.assert_array_equal(x["mask"], mask[:6])
    np.testing.assert_array_equal(lock["oracle"], mask[6])
    calls = mask.sum((2, 3, 4))
    np.testing.assert_array_equal(lock["calls"], calls)
    expected = np.where(hid["error"], other, correct)
    observed = lock["observed"]
    np.testing.assert_array_equal(observed, np.where(mask, expected, -1))
    for key, changed in (
        ("fixes", hid["damaged"] & ~hid["error"]),
        ("breaks", ~hid["damaged"] & hid["error"]),
    ):
        np.testing.assert_array_equal(score[key], (mask & changed).sum((2, 3, 4)))

    locked = data.prior.read(8671)
    for i in range(2):
        confirm(public, observed, locked, data.prior.read(8669 + i), i, lock["pred"][i])
    target = _days(public, "current", "dates")
    np.testing.assert_array_equal(score["target"], target)
    check = recount(lock["pred"] == target, hid["start"], hid["end"])
    for key, value in check.items():
        np.testing.assert_allclose(score[key], value, rtol=0, atol=1e-12)
    adapted, unique = _gates(check)
    np.testing.assert_array_equal(score["adapted"], adapted)
    np.testing.assert_array_equal(score["unique"], unique)
    return {
        "run": 8680,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8669, 8670, 8671, 8677, 8678, 8679)],
        "layout": "Replay every damage suffix, two-state filtering, SQL visibility, decisions and stream bootstrap. Effective audits per world. Calls by first seven arms and world. Direct controls reuse filter replies.",
    }, {
        "verified": np.asarray(True),
        "effectiveAudits": audits,
        "prefixChecks": np.asarray(64),
        "calls": calls,
        "posteriorError": np.asarray(np.max(np.abs(x["posterior"] - posterior))),
        "windowError": np.asarray(np.max(np.abs(x["window"] - window))),
        "intervalError": np.asarray(
            np.max(np.abs(score["interval"] - check["interval"]))
        ),
        "adapted": adapted,
        "unique": unique,
    }


if __name__ == "__main__":
    data.io.save(data.file(8680, "verify"), *report())
