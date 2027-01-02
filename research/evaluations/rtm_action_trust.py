"""R785. Cross trust during information acquisition with trust at prediction time."""

import numpy as np
import rtm_cause_probe as probe
import torch

b, profile = probe.b, probe.profile


def stream(args, chooser, ask):
    first, prior, rows, slots, surveys, _ = args
    filters = [profile.noise.causes.Filter(initial, prior) for initial in (prior, torch.lerp(prior, first, 0.5))]
    actions = {}
    out = []
    for i, (obs, base, point, _) in enumerate(rows):
        before = [m.observe(obs, base) for m in filters]
        chosen = point
        reply = None
        if i in slots:
            values = [[profile.noise.value(mass, p, 0.01) for p in range(1, 4)] for mass in before]
            chosen = max(range(1, 4), key=lambda p: (values[chooser][p - 1], p == point, -p))
            p = [a for a in range(4) if a != surveys[i][2]][chosen - 1]
            actions[i] = p
            reply = ask(i, p)
        out.append([float(profile.finish(m, obs, chosen, reply)[1::2].sum()) for m in filters])
    assert len(actions) == 8
    return np.asarray(out).T, actions


def contrast(delta, novel, original):
    report = b.pooled(delta, novel)
    direction = 1 if report["gain"] >= 0 else -1
    v = b.pooled(direction * delta, novel)
    complete = v["gain"] >= 0.001 and v["interval"][0] > 0 and v["novel"] >= 0 and min(v["perRun"]) >= -0.0005
    report.pop("pass")
    return report | {
        "original": float(delta[original].mean()),
        "swapped": float(delta[~original].mean()),
        "advance": ("use" if direction == 1 else "ignore") if complete else None,
    }


def main():
    torch.set_num_threads(1)
    arc = probe.read()
    extra = b.fresh.read(probe.ROOT / "rtm-autoresearch-782-extra.json.gz")
    cases = arc["sealed"]["data"]["cases"]
    novel = np.array([c["novel"] for c in cases])
    original = np.array([not c["swapped"] for c in cases])
    errors = []
    divergence = []
    for args, replies, ref, labels in probe.panels(arc, extra):
        results = []
        for which in (0, 1):
            used = []

            def ask(i, p, used=used, replies=replies):
                used.append(i)
                return replies[i, p]

            results.append(stream(args, which, ask))
            assert len(used) == len(set(used)) == 8
        (ignore, left), (both, right) = results
        np.testing.assert_allclose(both[1], [c["direct"]["value"] for c in ref], atol=1e-10, rtol=0)
        assert right == {i: c["choices"]["value"] for i, c in enumerate(ref) if c["choices"]}
        different = [i for i in sorted(right) if right[i] != left[i]]
        if different:
            np.testing.assert_array_equal(ignore[:, : different[0]], both[:, : different[0]])
        divergence.append(different)
        errors.append((np.stack([ignore, both]) - labels) ** 2)
    loss = np.concatenate(errors, axis=-1)
    assert loss.shape == (2, 2, 2048)
    comparisons = {
        name: contrast(diff, novel, original)
        for name, diff in (
            ("actionGivenTrust", loss[0, 1] - loss[1, 1]),
            ("actionGivenIgnore", loss[0, 0] - loss[1, 0]),
            ("forecastGivenTrust", loss[1, 0] - loss[1, 1]),
            ("forecastGivenIgnore", loss[0, 0] - loss[0, 1]),
        )
    }
    b.decoder.print_report(
        {
            "run": 785,
            "newTargets": 0,
            "source": arc["seal"],
            "order": ["ignore", "trust"],
            "brierActionByForecast": loss.mean(-1).tolist(),
            "divergentScopes": sum(bool(d) for d in divergence),
            "divergentSlots": sum(map(len, divergence)),
            "firstDivergence": [d[0] if d else None for d in divergence],
            "comparisons": comparisons,
            "advance": comparisons["actionGivenTrust"]["advance"],
        }
    )


if __name__ == "__main__":
    main()
