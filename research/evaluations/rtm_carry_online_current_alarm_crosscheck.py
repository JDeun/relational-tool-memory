"""Cross-check published R2280 and R2283 files with separate risk and bootstrap calculations."""

import json

import numpy as np
import rtm_carry_online_current_alarm_trial as t
import torch


def report():
    s = t.seal
    items, key, doc = s.load()
    assert key == "1650a3dde44583dd49d5ece640d06a9c771522e98a2eaa6d3d34dd9e5d472e3e"
    ref = json.loads(s.SEAL.with_name("rtm-autoresearch-2280-alarms.json").read_text())
    parts = json.loads(s.SEAL.with_name("rtm-autoresearch-2283-parts.json").read_text())
    assert ref["seal"] == parts["seal"] == key
    y = []
    ph = []
    for item in items:
        v = item["version"]
        raw = t.panel.b.fresh.read(s.target(v))
        assert raw["publication"] == "5473aaa7b7aad77530a97d9103494f73b0fd1565"
        a, b = t.decode(item, raw, key)
        y.extend(a)
        ph.extend(b)
        assert s.sha(s.target(v)) == ref["sources"][str(v)]["sha256"]
    p = doc["forecast"]
    c = doc["choices"]
    names = list(doc["names"])
    loss = (p - np.array(y)[:, None, :]) ** 2
    risk = loss[:, :, 0, :] * 0.5 + loss[:, :, 1:, :].sum(axis=2) / 16
    matched = np.array([e["matched"] for e in items]).reshape(-1, 1).astype(bool)
    novel = np.array([e["data"]["novel"] for e in items]).reshape(-1, 1).astype(bool)
    ph = np.array(ph)
    num = 0
    for ix, sk in enumerate(["usual", "shifted"]):
        block = slice(128 * ix, 128 * (ix + 1))
        pred = ref["rows"][sk]
        for i, name in enumerate(names):
            assert abs(risk[i, block].mean() - pred["brier"][name]) < 1e-13
        m = ph[block]
        masks = {
            "all": np.ones_like(m, bool),
            "change": m == 1,
            "fault": m == 2,
            "matchedReturn": (m == 3) & matched[block],
            "returnedFault": m == 4,
            "novel": np.broadcast_to(novel[block], m.shape),
        }
        rng = np.random.default_rng(228001 + ix)
        draws = rng.multinomial(32, np.full(32, 1 / 32), size=(20000, 4))

        def verify(delta, mask, row, draws=draws):
            nonlocal num
            ts = mask.sum(axis=1).reshape(4, 32)
            summed = np.where(mask, delta, 0).sum(axis=1).reshape(4, 32)
            den = (draws * ts).sum((1, 2))
            sums = (draws * summed).sum((1, 2))
            assert row["n"] == mask.sum()
            if row["n"]:
                q = sums[den > 0] / den[den > 0]
                assert abs(row["mean"] - summed.sum() / ts.sum()) < 1e-13
                np.testing.assert_allclose(
                    row["bounds"], np.percentile(q, [2.5, 97.5]), atol=1e-13, rtol=0
                )
            else:
                assert row["mean"] is None and row["bounds"] is None
            num += 1

        for arm in ["internal", "mix_internal"]:
            i = names.index(arm)
            r = pred[arm]
            for k, v in r["gains"].items():
                j = names.index(k)
                decisions = c[i, block] != c[j, block]
                assert (
                    abs(
                        v["changed"]
                        - (0.5 * decisions[:, 0] + decisions[:, 1:].sum(1) / 16).mean()
                    )
                    < 1e-14
                )
                for mask in ["all", "matchedReturn"]:
                    verify(risk[j, block] - risk[i, block], masks[mask], v[mask])
                    if arm == "internal" and k in parts["rows"][sk] and v[mask]["n"]:
                        table = parts["rows"][sk][k][mask]
                        assert (
                            abs(
                                table["one"]["mean"]
                                + table["both"]["mean"]
                                - v[mask]["mean"]
                            )
                            < 1e-14
                        )
            for k, v in r["protected"].items():
                verify(risk[-1, block] - risk[i, block], masks[k], v)
            verify(
                risk[-1, block] - risk[i, block] - 0.0001 / 64,
                masks["all"],
                r["netVsNone"],
            )
    print("verified", num, "contrasts and intervals", len(y) * 64, "signed requests")


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
