"""R8992. Freeze two source policies and balanced execution order."""

import numpy as np
import rtm_repair_memodayaxis_data as data


def report():
    import rtm_repair_memodayalignment_data as prev
    from rtm_repair_memodayalignment_layer import Router
    from rtm_repair_memodaycohort_fit import restore
    from rtm_repair_memodaycohort_layer import make_state
    from rtm_repair_memodaymigration_policy import posterior, priors
    from rtm_repair_memodayorderless_policy import correct

    obs = data.read(8991)
    w = prev.read(8974)
    net = Router(restore(w, "full"), float(w["coefficient"])).eval()
    h, c, a, y = (obs[k] for k in ("history", "changed", "actions", "replies"))
    x = make_state(h, c, a, y)
    net.write(x)
    p = net().double().sigmoid().numpy()
    fixed, mask = correct(p, x)
    joint = priors(h, c)[0].reshape(16, 256)
    direct = posterior(joint, a, y[..., 1] == y[..., 2])
    np.testing.assert_allclose(direct[mask], 0.5, rtol=0, atol=1e-12)
    rng = np.random.default_rng(899104)
    return {
        "run": 8992,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8974, 8991)],
        "seed": 899104,
        "layout": "Precomputed source probability for corrected neural and exact mixed rules. Each 32-report block has its own random permutation.",
    }, {
        "prob": np.stack([fixed, direct]).reshape(2, 2, 64),
        "order": np.stack([rng.permutation(7) for _ in range(16)]),
        "mask": mask,
    }


if __name__ == "__main__":
    data.io.save(data.file(8992, "extra"), *report())
