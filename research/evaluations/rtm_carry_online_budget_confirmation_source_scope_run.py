"""R5743/44. Persist all receipts and project evidence applicable to the target."""

import argparse
from dataclasses import replace

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_metrics as metrics
import rtm_carry_online_budget_confirmation_source_scope_tools as tools
import rtm_carry_online_budget_confirmation_source_service_replay as prior
import torch
from safetensors.torch import load_file

from rtm_model.memory import Observation, RelationMemory, State
from rtm_model.probes import ProbeStudy, validate_receipt

score = prior.score
REG = "c886de9f1f9febea3bdb588fcc25640c34835568"
WEIGHTS = score.ROOT.parent / "models" / "rtm-persistent-functional.safetensors"
LOCK = "5ebf629f01770849c12f5a9aab9cdab3cb9e06a580dbc18bd1d323061863b337"
DEST = score.path(5744, "scope_predictions")
CAUSES = ("transient", "local", "pair", "global")
# Each hypothesis specifies the changed roles, including T (never probed).
SCOPES = (frozenset(), frozenset("S"), frozenset("SP"), frozenset("SPCT"))
KEYS = ("run", "registration", "weights", "arms", "causes")


def make_memory():
    if score.check.sha(WEIGHTS) != LOCK:
        raise ValueError("Persistent weights changed")
    memory = RelationMemory().eval().requires_grad_(False)
    memory.load_state_dict(load_file(str(WEIGHTS)), strict=True)
    return memory


def record(index, descriptor, bit):
    key = f"receipt-{index:02d}"
    return Observation(
        key, key, descriptor, int(bit), "intervention" if index >= 10 else "observation"
    )


def study(probes, old):
    return ProbeStudy(
        probes,
        tuple(
            (
                name,
                tuple(
                    old[j + 4].rejected ^ int(role in scope)
                    for j, role in enumerate("SPC")
                ),
            )
            for name, scope in zip(CAUSES, SCOPES, strict=True)
        ),
    )


def selected(ledger, plan):
    """The immutable ledger retains every event. Only the read projection changes."""
    name = plan.conclusion(ledger)
    if name is None:
        return -1, ledger[:9]
    index = CAUSES.index(name)
    shared = int("T" in SCOPES[index])
    keep = []
    for j, r in enumerate(ledger):
        if 4 <= j <= 6 and shared:
            continue
        if j >= 9:
            position = plan.descriptors.index(r.descriptor)
            difference = r.rejected ^ ledger[4 + position].rejected
            if difference != shared:
                continue
        keep.append(r)
    return index, tuple(keep)


def direct(old, cause):
    if cause < 0:
        return [0.5, 0.5]
    changed = int("T" in SCOPES[cause])
    first = old[3].rejected ^ old[0].rejected ^ old[4].rejected ^ changed
    return [float(first), float(first ^ old[0].rejected ^ old[7].rejected)]


def nearest(rows, queries):
    result = []
    for query in queries:
        same = [r for r in rows if r.descriptor[:4] == query[:4]]
        if not same:
            result.append(0.5)
            continue
        dist = [
            sum(a != b for a, b in zip(r.descriptor[4:], query[4:], strict=True))
            for r in same
        ]
        tied = [r.rejected for r, d in zip(same, dist, strict=True) if d == min(dist)]
        result.append((sum(tied) + 0.5) / (len(tied) + 1))
    return result


def state(m):
    return State(*(getattr(m, "_state_" + name) for name in State._fields))


def view(m, queries, *, remove=False):
    st = state(m)
    if remove:
        st = st._replace(relations=torch.zeros_like(st.relations))
    q = st.keys.new_tensor(queries)[None]
    supported = m.supported(st, q)[0]
    p = m.read_state(st, q).sigmoid()[0]
    return torch.where(supported, p, 0.5).double().numpy(), supported.numpy()


def compare(first, second):
    errors = []
    for a, b in zip(first, second, strict=True):
        if a.shape != b.shape:
            raise ValueError("Corrected state changed dimensions")
        errors.append(float((a.double() - b.double()).abs().max()))
    return errors


def project(m, projection, plan, queries):
    rows = m.observations
    cause, keep = selected(rows, plan)
    projection.replace_observations(keep)
    p, support = view(projection, queries)
    ids = np.array([r in keep for r in rows], dtype=bool)
    return cause, ids, p, support


class Session:
    """One blinded prediction session. No episode IDs or future outcomes."""

    def __init__(self, m, projection, layout, results, alert):
        self.memory, self.projection = m, projection
        history, self.probes, self.queries = tools.descriptors(*layout)
        old = tuple(
            record(j, d, y)
            for j, (d, y) in enumerate(zip(history, results, strict=True))
        )
        self.study = study(self.probes, old)
        self.epoch = object()
        m.replace_observations(old)
        self.original, self.support = view(m, self.queries)
        m.observe(record(9, self.probes[0], alert))
        self.actions = []
        self.levels = []

    def choose(self):
        m = self.memory
        survivors = self.study.survivors(m.observations)
        plan = self.study.plan(
            m.revision, survivors, m.predict(self.probes), epoch=self.epoch
        )
        if plan is None or len(self.actions) >= 2:
            raise ValueError("Probe outside two-step plan")
        return self.probes.index(plan.descriptor), plan

    def receive(self, action, plan, bit):
        m = self.memory
        item = record(10 + len(self.actions), self.probes[action], bit)
        validate_receipt(plan, m.revision, item, epoch=self.epoch)
        m.observe(item)
        self.actions.append(action)
        remaining = self.study.survivors(m.observations)
        shared = {"T" in SCOPES[CAUSES.index(name)] for name, _ in remaining}
        self.levels.append((len(remaining), len(shared) == 1))

    def finish(self):
        m, p = self.memory, self.projection
        if len(self.actions) != 2 or len(m.observations) != 12:
            raise ValueError("Incomplete evidence")
        receipt = m.observations
        current = state(m)
        all_p, all_s = view(m, self.queries)
        cause, keep, selected_p, selected_s = project(m, p, self.study, self.queries)
        clean = state(p)
        no_rel, no_rel_s = view(p, self.queries, remove=True)
        retained = p.observations
        predicted = np.array(
            [
                selected_p,
                self.original,
                all_p,
                no_rel,
                nearest(retained, self.queries),
                direct(receipt, cause),
            ]
        )
        support = np.stack([selected_s, self.support, all_s, no_rel_s])

        # Corrupt the first stored answer, leaving both actual executions alone.
        r = receipt[10]
        m.correct(replace(r, rejected=1 - r.rejected))
        bad, _, damaged, damaged_s = project(m, p, self.study, self.queries)
        m.correct(r)
        repaired, mask, restored, restored_s = project(m, p, self.study, self.queries)
        if m.observations != receipt or p.observations != retained or repaired != cause:
            raise ArithmeticError("Receipt or hypothesis restoration")
        np.testing.assert_array_equal(keep, mask)
        np.testing.assert_array_equal(selected_s, restored_s)
        error = (
            compare(current, state(m))
            + compare(clean, state(p))
            + [abs(selected_p - restored).max()]
        )
        return {
            "actions": self.actions,
            "survivors": self.levels,
            "evidence": [r.rejected for r in receipt],
            "descriptor": [r.descriptor for r in receipt],
            "queries": self.queries,
            "keep": keep,
            "predicted": cause,
            "predictions": predicted,
            "support": support,
            "badCause": bad,
            "damaged": damaged,
            "damagedSupport": damaged_s,
            "restored": restored,
            "stateError": error,
        }


@torch.no_grad()
def replay(provider=None, saved=None):
    if (provider is None) == (saved is None):
        raise ValueError("Select either fresh receipts or a stored replay")
    torch.set_num_threads(1)
    m, projection = make_memory(), make_memory()
    results = []
    for i in range(tools.EPISODES):
        if provider is not None:
            layout = tools.layout(i)
            past = provider.history(i)
            alert = provider.alert(i)
        else:
            layout = tuple(map(int, saved["layout"][i]))
            evidence = saved["evidence"][i]
            past = evidence[:9]
            alert = evidence[9]
        session = Session(m, projection, layout, past, alert)
        for j in range(2):
            action, plan = session.choose()
            if provider is not None:
                answer = provider.probe(i, action)
            else:
                if action != saved["actions"][i, j]:
                    raise ValueError("Action changed")
                answer = evidence[10 + j]
            session.receive(action, plan, answer)
        results.append(dict(session.finish(), layout=layout))
    arrays = {k: np.stack([r[k] for r in results]) for k in results[0]}
    arrays["ids"] = np.arange(len(results))
    return arrays


def report(acquire):
    raw = DEST.with_suffix(".npz")
    if acquire:
        if DEST.exists() or raw.exists():
            raise FileExistsError("Use replay for recorded receipts")
        r = replay(provider=tools.Provider())
    else:
        score.verify_pair(DEST)
        with np.load(raw) as saved:
            r = replay(saved=saved)
    doc = {
        "run": 5744,
        "registration": REG,
        "weights": LOCK,
        "arms": metrics.ARMS,
        "causes": CAUSES,
        "episodes": tools.EPISODES,
        "executions": len(r["ids"]) * 12,
        "maxError": float(r["stateError"].max()),
        "abstentions": np.logical_not(r["support"]).sum((0, 2)).tolist(),
        "axes": {
            "ids": "one per independently reset episode",
            "layout": "sentinel capability then active axis",
            "evidence": "receipt-00 to receipt-11, group per receipt, interventions 10 and 11",
            "actions": "S=0 P=1 C=2 in execution order",
            "survivors": "probe then remaining candidates and T scope determined flag",
            "predictions": "arm then target, 0.5 where unsupported",
            "support": "selected, old, all, noRelation then target",
            "stateError": "all then filtered State fields, then prediction max error",
            "badCause": "-1 if not identifiable after the receipt is altered",
        },
    }
    return doc, r


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    score.source.store_results(*report(parser.parse_args().acquire), DEST, KEYS)
