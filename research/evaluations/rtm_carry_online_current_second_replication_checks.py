"""Independent checks for R3178 history weights, family sampling and contrasts."""

import json

import numpy as np
import rtm_carry_online_current_second_replication as run

PATH = run.PILOT.with_name("rtm-autoresearch-3178-second-replication.json")


def check():
    assert (
        run.panel.seal.sha(PATH)
        == "1ec2a061d6bb0c117488cfb4e3b1cacf96040526d93de6cbbe10c73617d1b702"
    )
    doc = json.loads(PATH.read_text())
    assert doc["names"] == list(run.NAMES)
    assert len(doc["rows"]) == 24
    for key, row in doc["rows"].items():
        values = np.asarray(row["byTrial"])
        counts = np.array(row["counts"])
        assert (counts > 0).all() and values.shape == (5, 6)
        assert not values[:, 0].any()
        if key.endswith("/all"):
            assert (counts == 8192).all()
        ref = np.average(values, axis=0, weights=counts)
        np.testing.assert_allclose(
            ref, [row["mean"][n] for n in doc["names"]], atol=1e-17, rtol=0
        )
    assert len(doc["primary"]["contrasts"]) == 16
    for tag, r in doc["primary"]["contrasts"].items():
        env, schedule, a, b = tag.split("/")
        row = doc["rows"][f"{env}/{schedule}/all"]["mean"]
        assert abs(row[a] - row[b] - r["mean"]) < 1e-16
        assert r["lower"] < r["mean"]
    # Constant stratum means must remain fixed. Perfectly paired histories
    # must remain paired, even though each family varies within a draw.
    family = np.arange(20).repeat(32).reshape(5, 128)
    x = np.arange(640).reshape(5, 128)
    z, boot = run.bootstrap(np.stack([family, x, 2 * x + family], axis=-1), 317801)
    np.testing.assert_array_equal(z, [9.5, 319.5, 648.5])
    assert (boot[:, 0] == 9.5).all() and boot[:, 1].std() > 0
    np.testing.assert_allclose(boot[:, 2], 2 * boot[:, 1] + 9.5, rtol=0, atol=2e-13)
    assert abs(boot[:, 1].std() - np.sqrt((32**2 - 1) / 12 / 640)) < 0.01
    print("24 pooled rows, 16 contrasts and stratified paired draws checked")


if __name__ == "__main__":
    check()
