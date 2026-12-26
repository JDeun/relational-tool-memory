"""R5960. Independently test all transformations and optimal one-bit decisions."""

from itertools import product

import numpy as np
import rtm_dispatch_score as score
import rtm_identifier_verify as replay

p = score.plan
codec = score.codec


def counterfactuals():
    # Index by actual sender and receiver. Never passed to the policy.
    outcomes = np.empty((4, 4, 4, 31), int)
    probes = np.empty((4, 4, 4), int)
    for f, name in enumerate(codec.FAMILIES):
        for s, (src, dst) in enumerate(product((0, 1), repeat=2)):
            standard = codec.record(name, 0)
            wires = [codec.encode(name, k, standard) for k in (0, 1)]

            def accepts(wire, name=name, dst=dst, standard=standard):
                try:
                    return codec.decode(name, dst, wire) == standard
                except ValueError:
                    return False

            probes[f, :, s] = [
                0,
                wires[src] == wires[0],
                accepts(wires[0]),
                accepts(wires[src]),
            ]
            for n in range(31):
                record = codec.record(name, n + 1)
                payload = codec.encode(name, src, record)
                for step in range(4):
                    msg = payload
                    if step == 3:
                        outcomes[f, s, step, n] = 3
                        continue
                    try:
                        if step == 1:
                            msg = codec.encode(name, 1, codec.decode(name, 0, msg))
                        elif step == 2:
                            msg = codec.encode(name, 0, codec.decode(name, 1, msg))
                        observed = codec.decode(name, dst, msg)
                        result = 0 if observed == record else 2
                    except ValueError:
                        result = 1
                    outcomes[f, s, step, n] = result
    return probes, outcomes


def verify(v, r):
    bits, outcomes = counterfactuals()
    np.testing.assert_array_equal(bits, np.broadcast_to(v["probe"], bits.shape))
    np.testing.assert_array_equal(
        outcomes, np.broadcast_to(v["status"][..., None], outcomes.shape)
    )
    actual = np.array([0, 100, 200, 65])[outcomes]
    for idx in np.ndindex(v["expected"].shape):
        m, f, h, w = idx
        k, zero, one = v["decisions"][idx]
        # Compute expected minima on each information partition separately.
        counts = v["counts"][:, h]
        weights = [
            counts[0],
            (counts[0] + counts[1]) / 2,
            counts[2],
            counts[0],
            counts[0],
            counts[w],
        ][m]
        options = []
        for probe in {3: [0], 4: [3]}.get(m, range(4)):
            cost = 0 if probe == 0 else 120
            actions = []
            for flag in (0, 1):
                relevant = weights * (bits[f, probe] == flag)
                values = relevant @ actual[f].mean(-1)
                actions.append(values.argmin())
                cost += values.min()
            options.append((cost, probe, *actions))
        if min(options) != (v["expected"][idx], k, zero, one):
            raise AssertionError(idx)
        for state, bit in enumerate(bits[f, k]):
            key = (*idx, state)
            action = one if bit else zero
            if bit != r["bit"][key] or action != r["action"][key]:
                raise AssertionError("Changed action")
            np.testing.assert_array_equal(r["status"][key], outcomes[f, state, action])
    np.testing.assert_array_equal(r["risk"], v["risk"])
    reconstructed = r["fractions"] @ np.array([0, 1, 2, 0.65]) + 0.06 * r[
        "inspections"
    ].mean(2)
    np.testing.assert_allclose(reconstructed, r["loss"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(r["fractions"].sum(-1), 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(r["loss"][0], r["loss"][4])
    if (r["loss"][-1:] > r["loss"] + 1e-12).any():
        raise AssertionError("Oracle dominated")
    return outcomes.size


def main():
    for n, mod in ((5958, p), (5959, score)):
        replay.compare(mod.DEST, score.PINS[n], mod.report()[1])
    v = p.io.load(p.DEST, score.PINS[5958])
    r = p.io.load(score.DEST, score.PINS[5959])
    n = verify(v, r)
    print(
        "Checked",
        n,
        "counterfactual actions and",
        r["status"].size,
        "frozen policy outcomes.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
