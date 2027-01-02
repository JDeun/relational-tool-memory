"""Keep all prospective distributions and decisions separate from evaluator answers."""

import hashlib
import json
import sys

import numpy as np
import rtm_revive_cell as cell
import rtm_revive_direct as direct
import rtm_revive_stream as stream
from rtm_revive_audit import audit
from rtm_revive_policy import plan

CONTROLS = (*direct.KEYS, "lru", "advantage", "late", "removed")


def mix(p):
    result = p * (1 - 1e-6)
    result[:, 7] += 1e-6
    return result


def decisions(w, h):
    prior, hidden = cell.read(w, h)
    return (*hidden, prior, *plan(h, mix(prior)))


def compare(left, right):
    return len(left) == len(right) and all(
        a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        for a, b in zip(left, right, strict=True)
    )


def reversibility(w, h):
    memory = stream.packed(h)
    original = decisions(w, stream.unpacked(memory))

    def flip():
        # The second most recent frame occupies bytes 4 and 5.
        memory[:, 4:6] ^= 255
        return decisions(w, stream.unpacked(memory))

    corrupted = flip()
    assert compare(original, flip())
    assert compare(corrupted, flip())
    assert compare(original, flip())
    assert np.array_equal(stream.unpacked(memory), h)
    affected = (np.arange(len(h)) // 16) % 2 == 0
    memory[affected, 4:6] ^= 255
    other = decisions(w, stream.unpacked(memory))
    assert compare([a[~affected] for a in original], [b[~affected] for b in other])
    return corrupted[-4:], original[-4:]


def checked(h, p):
    smooth = mix(p)
    report = plan(h, smooth)
    value, choice, decode, _ = report
    # Deterministic coverage of an entire trajectory across staggered independent rows.
    indices = np.arange(len(h))
    idx = indices[indices % 16 == (indices // 16) % 16]
    gap = 0.0
    action_diff = 0
    decode_diff = 0
    for i in idx:
        m, c, d = audit(h[i], smooth[i])
        gap = max(gap, float(np.max(abs(value[i] - m))))
        action_diff += int(c != choice[i])
        decode_diff += int((d != decode[i]).sum())
    if gap > 1e-10:
        raise ArithmeticError("inconsistent observation value")
    return report, {
        "count": len(idx),
        "error": gap,
        "actions": action_diff,
        "decoders": decode_diff,
    }


def train(repeat):
    data, _ = stream.generate(repeat, False)
    h, y = stream.seen(data)
    state = direct.fit(h, y)
    weights = {}
    traces = {}
    protected = direct.cost(state)
    for mode in cell.MODES:
        w, loss = cell.fit(h, y, 509103001 + repeat, mode)
        weights[mode] = w
        protected[mode] = sum(x.size for x in w)
        traces[mode] = loss
    if max(protected.values()) > 1024:
        raise ValueError("too many parameters")
    checksums = {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in state.items()}
    for k, w in weights.items():
        checksums[k] = hashlib.sha256(b"".join(v.tobytes() for v in w)).hexdigest()
    return state, weights, {"parameters": protected, "hash": checksums, "loss": traces}


def decide(h, retained, state, weights):
    priors = direct.infer(state, h)
    for mode, w in weights.items():
        priors[mode] = cell.read(w, h, mode)[0]
    w = weights["inside"]
    for key, sign in [("erase", 0), ("reverse", -1)]:
        priors[key] = cell.read(w, h, sign=sign)[0]
    policies = {}
    checks = {}
    for k, p in priors.items():
        policies[k], checks[k] = checked(h, p)
    for k, hist in retained.items():
        policies[k], checks[k] = checked(hist, direct.infer(state, hist)["pooled"])
    policies["bad"], normal = reversibility(w, h)
    assert compare(normal, policies["inside"])
    ref = cell.reference(w, h)
    delta = float(np.max(abs(ref - priors["inside"])))
    assert delta < 1e-10
    other = plan(h, mix(ref))
    external = [int((a != b).sum()) for a, b in zip(other[1:], normal[1:], strict=True)]
    assert external == [0, 0, 0]
    refcheck = {
        "delta": delta,
        "disagreements": external,
        "restored": True,
        "isolated": True,
    }
    return policies, checks, refcheck


def observe(config, actions):
    # One actual call per request to the selected service.
    return stream.encode(config[np.arange(len(actions)), actions], stream.PROBE)


def apply(policies, config):
    n = len(config)
    actions, pred, obs = {}, {}, {}

    def query(name, read, inspect):
        _, a, _, _ = policies[inspect]
        _, _, lookup, _ = policies[read]
        o = observe(config, a)
        actions[name] = a.tolist()
        obs[name] = o.tolist()
        pred[name] = lookup[np.arange(n), a, o].tolist()

    for k in policies:
        query(k, k, k)
    query("inside_logistic_action", "inside", "logistic")
    query("logistic_inside_action", "logistic", "inside")
    pred["blind"] = policies["inside"][3].tolist()
    actions["blind"] = [-1] * n
    return pred, actions, obs


def trial(repeat):
    state, weights, info = train(repeat)
    configs, shift = stream.generate(repeat, True)
    rows, ticks = shift.shape
    raw_h, feedback = stream.seen(configs)
    h = stream.unpacked(stream.packed(raw_h))
    assert np.array_equal(raw_h, h)
    retained = {
        k: stream.retained(h, feedback, rows, ticks, k == "advantage")
        for k in ("lru", "advantage")
    }
    policies, checks, refcheck = decide(h, retained, state, weights)
    config = configs[:, 4:].reshape(-1, 4)
    pred, actions, obs = apply(policies, config)
    return {
        "repeat": repeat,
        "rows": rows,
        "ticks": ticks,
        "controls": list(CONTROLS),
        "fitted": info,
        "packed": stream.packed(h).tolist(),
        "pred": pred,
        "actions": actions,
        "obs": obs,
        "answers": stream.truth(config).tolist(),
        "past": stream.pair(h).tolist(),
        "kind": stream.kinds(h, feedback),
        "shift": shift.ravel().tolist(),
        "checks": checks,
        "external": refcheck,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            trial(int(sys.argv[1])),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
