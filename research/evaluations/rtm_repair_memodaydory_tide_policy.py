"""Tide selection, isolated replay and aggregate calibration."""

import numpy as np
import rtm_repair_memodaydory_tide_fit as fit
import torch
from rtm_repair_memodaydory_tide_bayes import predict, profile
from rtm_repair_memodaydory_tide_grade import ARMS, CHOICE_ARMS, SEEDS


def binary(mask):
    return "".join("1" if b else "0" for b in mask)


def disclose(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ArithmeticError("Expected a probability vector")
    return {"bits": binary(x > 0.5), "defer": binary((x >= 0.25) & (x <= 0.75))}


def store_model(net, prefix):
    return {prefix + k: v.numpy() for k, v in net.state_dict().items()}


def restore_model(raw, prefix, direct):
    model = fit.Controller(direct)
    model.load_state_dict(
        {k: torch.from_numpy(raw[prefix + k]) for k in model.state_dict()}
    )
    return model.eval()


def choose(rows, data, models):
    pending = fit.base_features(rows)[1:]
    index = fit.prompt_index(len(rows))
    private = {}
    actions = {"fixed": "1" * len(index)}
    with torch.no_grad():
        for arm in ("internal", "folded", "direct", "zero"):
            net = models["direct" if arm == "direct" else "internal"]
            risk = net(
                pending,
                data,
                index,
                folded=arm == "folded",
                direction=0 if arm == "zero" else 1,
            )[..., 1].sigmoid()
            if not torch.isfinite(risk).all():
                raise ArithmeticError("Invalid option risk")
            private["risk_" + arm] = risk.numpy()
            actions[arm] = "".join(str(i) for i in risk.argmin(dim=0).tolist())
    for arm in ("mixture", "flat"):
        actions[arm] = "".join(
            str(profile(r, flat=arm == "flat")["arm"]) * 2 for r in rows
        )
    if actions.keys() != set(CHOICE_ARMS) or set(actions["zero"]) != {"0"}:
        raise ValueError("Expected all policies and a tied zero state")
    return actions, private


@torch.no_grad()
def forecast(rows, data, models, choices, lookup):
    """Answer only from the pair selected for that method, language and world."""
    before = fit.base_features(rows)[0]
    index = fit.prompt_index(len(rows))
    old = torch.tensor(
        [fit.prior_bit(r) for r in rows], dtype=torch.bool
    ).repeat_interleave(2)
    out = {}
    private = {}
    for arm in (
        "internal",
        "folded",
        "direct",
        "fixed",
        "zero",
        "reverse",
        "edited",
        "withdrawn",
        "restored",
        "before",
    ):
        action = choices.get(arm, choices["internal"])
        revision = arm if arm in ("edited", "withdrawn", "restored") else "live"
        features = (
            before
            if arm == "before"
            else fit.next_features(rows, action, lookup, revision=revision)
        )
        controller = models["direct" if arm == "direct" else "internal"]
        direction = {"zero": 0, "reverse": -1}.get(arm, 1)
        result = controller(
            features, data, index, folded=arm == "folded", direction=direction
        )
        signed = torch.where(old, result[:, 0], -result[:, 0])
        private[arm + "_logit"] = signed.numpy()
        out[arm] = signed.sigmoid().numpy()
        if arm in ("internal", "restored", "withdrawn", "before"):
            # Retain the actual layer 8 feature change on the worker only.
            delta = 4 * controller.write(features)
            private[arm + "_change"] = fit.effect(
                data, index, delta, folded=False
            ).numpy()
    for arm, source in (
        ("oracleAtInternal", "internal"),
        ("mixture", "mixture"),
        ("flat", "flat"),
    ):
        out[arm] = np.array(
            [
                predict(rows[i // 2], lookup(i // 2, k), flat=arm == "flat")
                for i, k in enumerate(choices[source])
            ],
            np.float64,
        )
    if out.keys() != set(ARMS):
        raise KeyError("Missing predictions")
    return {k: disclose(v) for k, v in out.items()}, {**out, **private}


def summarize(raw, targets, published, choices):
    if len(targets) != 576 or any(
        type(y) is not int or y not in (0, 1) for y in targets
    ):
        raise ValueError("Expected the validation outcomes")
    y = np.repeat(np.array(targets, dtype=np.float64), 2)
    result = {}
    for seed in SEEDS:

        def at(k, seed=seed):
            return raw[seed + "_" + k]

        if (
            any(at(k).shape != y.shape for k in ARMS)
            or {k: disclose(at(k)) for k in ARMS} != published[seed]
        ):
            raise ValueError("Wrong archived decision")

        def exact(a, b, at=at):
            return all(
                at(a + t).tobytes() == at(b + t).tobytes()
                for t in ("", "_change", "_logit")
            )

        def calibration(x, y=y):
            confidence = np.maximum(x, 1 - x)
            hit = (x > 0.5) == y
            sure = confidence > 0.75
            return {
                "totalHigh": int(sure.sum()),
                "hitsHigh": int(hit[sure].sum()),
                "confidenceHigh": float(confidence[sure].mean())
                if sure.any()
                else None,
                "meanConfidence": float(confidence.mean()),
                "meanBias": float(confidence.mean() - hit.mean()),
            }

        same = np.array(
            [
                a == b
                for a, b in zip(
                    choices[seed]["internal"], choices[seed]["folded"], strict=True
                )
            ]
        )
        fold = np.abs(at("internal") - at("folded"))
        z = at("oracleAtInternal")
        unclear = (z > 0) & (z < 1)
        result[seed] = {
            "brier": {k: float(np.square(at(k) - y).mean()) for k in ARMS},
            "withdrawn": exact("withdrawn", "before"),
            "restored": exact("restored", "internal"),
            "maxFoldErrorSameAction": float(fold[same].max()) if same.any() else None,
            "calibration": {k: calibration(at(k)) for k in ARMS},
            "ambiguous": int(unclear.sum()),
            "internalOnAmbiguous": calibration(at("internal")[unclear], y[unclear])
            if unclear.any()
            else None,
            "excessTrust": int(
                (
                    (np.maximum(z, 1 - z) <= 0.75)
                    & (np.abs(at("internal") - 0.5) > 0.25)
                ).sum()
            ),
            "lawDefer": int((np.maximum(z, 1 - z) <= 0.75).sum()),
        }
    return result
