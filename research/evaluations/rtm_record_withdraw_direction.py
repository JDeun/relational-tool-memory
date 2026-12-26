"""R1134. Route trust by agreement with a measured counterfactual withdrawal."""

import json

import numpy as np
import rtm_record_utility_internal as trial
import torch

b, root, digest = trial.b, trial.root, trial.digest
PATH = root / "rtm-autoresearch-1134-forecasts.json.gz"
internal = trial.internal
direct = internal.direct
SHAPE = (2, 4, 8, 2, 64)


def decisions(effect, withdrawal, external):
    value = effect * withdrawal
    return {
        "toward": value > 0,
        "away": value < 0,
        "closer": abs(effect - withdrawal) < abs(withdrawal),
        "filter": effect * external > 0,
    }


def prepare():
    inputs = direct.read()
    x = np.array(inputs["held"]["x"])
    diff = (4 * (x[..., 7] - x[..., 15])).reshape(SHAPE)
    pairs = b.fresh.read(trial.task.pairs.PATH)
    assert digest(pairs) == trial.task.PRIOR
    base = np.asarray(pairs["outputs"]["conditional"]["active"])
    assert base.shape == SHAPE
    ctrl = b.fresh.read(direct.PATH)
    assert digest(ctrl) == trial.task.pairs.prior.study.BILINEAR
    prior = json.loads((root / "rtm-autoresearch-1007-internal.json").read_bytes())
    outputs, meta = {}, {}
    for m in internal.MODELS:
        path = root / f"rtm-autoresearch-1007-{m}.json.gz"
        assert b.decoder.sha256_file(path) == prior["models"][m]["sha256"]
        signals, proof = internal.verify(m, b.fresh.read(path))
        assert proof["valid"]
        a, z, c = [signals[k].reshape(SHAPE) for k in ("prior", "frozen", "learned")]
        withdrawal = a - z
        s = c - z
        np.testing.assert_allclose(
            s, signals["residual"].reshape(SHAPE), atol=1e-7, rtol=0
        )
        # Identical inputs and restoration must induce the same hard decision.
        assert np.array_equal(signals["residual"], signals["restored"])
        for key in ("removed", "retracted", "currentOnly"):
            assert not signals[key].any()
            assert not any(
                v.any()
                for v in decisions(
                    signals[key].reshape(SHAPE), withdrawal, diff
                ).values()
            )
        proposals = {"internal": s}
        proposals.update(
            {
                k: np.asarray(v["signal"]).reshape(SHAPE)
                for k, v in ctrl["outputs"].items()
            }
        )
        result = {}
        for key, effect in proposals.items():
            picks = decisions(effect, withdrawal, diff)
            reverse = decisions(-effect, -withdrawal, -diff)
            for label, take in picks.items():
                if key != "internal" and label not in ("toward", "filter"):
                    continue
                assert np.array_equal(take, reverse[label])
                result[key + "_" + label] = (base * take).tolist()
        assert len(result) == 10
        outputs[m] = result
        meta[m] = {
            "sha256": prior["models"][m]["sha256"],
            "valid": proof["valid"],
            "ties": int((withdrawal == 0).sum()),
            "sameSign": int((withdrawal * diff > 0).sum()),
            "nonzeroBoth": int(((withdrawal != 0) & (diff != 0)).sum()),
        }
    return {
        "run": 1134,
        "source": digest(prior),
        "direct": digest(ctrl),
        "base": digest(pairs),
        "outputs": outputs,
        "proofs": meta,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), doc["proofs"])
