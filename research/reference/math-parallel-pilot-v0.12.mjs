// Bounded witness: a selected merge becomes visible only after publication.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
import {canonical} from "./evidence-contract-v0.2.mjs";
import {cohort} from "./math-parallel-pilot-v0.6.mjs";
import {relationGraph} from "./math-parallel-pilot-v0.8.mjs";
import {fixture} from "./math-parallel-pilot-v0.11.mjs";
import {NeuralRevisionTrial} from "./math-revision-trial-v0.11.mjs";

const copy = value => JSON.parse(canonical(value));

function mergeOnce(parent, left, right) {
  const parents = parent.slots.filter(slot => slot.id === left || slot.id === right);
  assert.equal(parents.length, 2, "two distinct active parents required");
  assert(Number.isSafeInteger(parent.next + 1), "slot identity exhausted");
  const members = parents.flatMap(slot => slot.members).sort();
  return {next: parent.next + 1, slots: [
    ...parent.slots.filter(slot => slot.id !== left && slot.id !== right),
    {id: parent.next, members},
  ]};
}

function revisionPublication(options) {
  const {ledger, policy} = options;
  const {params, vocabRef, descriptorRef} = copy({
    params: options.params, vocabRef: options.vocabRef, descriptorRef: options.descriptorRef,
  });
  const trial = new NeuralRevisionTrial(options);
  let publication;

  const rowsAt = cutoff => policy.prepare(cutoff, cohort(ledger, cutoff, vocabRef, descriptorRef).rows).rows;
  const labelsActive = (cutoff, labels) => {
    const active = ledger.snapshot(cutoff).active;
    return labels.every(label => active.some(row => row.kind === "observation" &&
      row.captureRevision === label.capture && row.revision === label.revision));
  };

  return {
    trial,
    publish(left, right, beforeVisibility) {
      const decision = trial.decision;
      assert(!publication && decision?.accepted, "accepted unpublished trial required");
      assert.equal(ledger.size, decision.labelCutoff, "first-complete cutoff changed");
      const state = mergeOnce(decision.baselineStructure, left, right);
      assert.deepEqual(state, decision.selectedStructure, "selected partition is not this merge");
      assert.deepEqual(rowsAt(ledger.size), decision.correctedRows);
      assert(labelsActive(ledger.size, decision.labels));
      const nextPublication = copy({state, parents: [left, right].sort((a, b) => a - b),
        cutoff: ledger.size, parentCutoff: decision.repairCutoff, proposal: decision.proposalIdentity,
        rows: decision.correctedRows, labels: decision.labels});
      if (beforeVisibility) beforeVisibility(copy(nextPublication));
      publication = nextPublication;
      return copy(publication);
    },
    read(ref) {
      const view = policy.view(ref);
      if (!publication || view.cutoff <= publication.cutoff) return null;
      if (canonical(view.rows) !== canonical(publication.rows)) return null;
      // shortcut: scan bounded ledger prefixes for invalidation; index events before raising the cap.
      for (let cutoff = publication.cutoff + 1; cutoff <= view.cutoff; cutoff++) {
        if (canonical(rowsAt(cutoff)) !== canonical(publication.rows) || !labelsActive(cutoff, publication.labels)) return null;
      }
      return relationGraph(params, view.query, view.rows, publication.state, false).p;
    },
  };
}

function stage(retain = .01) {
  const f = fixture();
  const bank = revisionPublication({...f.options, mode: "compress", config: {lambda: .01, retain, minGain: .0001}});
  f.correct();
  const repaired = bank.trial.repair();
  const parents = repaired.state.slots.map(slot => slot.id);
  bank.trial.propose(mergeOnce(repaired.state, ...parents));
  f.labels(["OK", "OTHER_ERROR", "OK"]);
  bank.trial.evaluate();
  return {f, bank, parents};
}

function run() {
  const tests = [];
  function test(name, fn) { fn(); tests.push(name); }

  test("accepted merge becomes readable only in later captures", () => {
    const {f, bank, parents} = stage();
    const pub = bank.publish(...parents);
    assert.equal(bank.read(f.Q("historical")), null);
    assert.throws(() => bank.publish(...parents));
    const probe = f.probe("current", 7, 0, 0);
    const view = f.policy.view(probe);
    const p = relationGraph(f.options.params, view.query, view.rows, pub.state, false).p;
    pub.state.slots[0].members.length = 0;
    assert.deepEqual(bank.read(probe), p);
  });

  test("rejected, malformed and late publication fail closed", () => {
    const rejected = stage(0);
    assert.throws(() => rejected.bank.publish(...rejected.parents), /accepted/);
    const {f, bank, parents} = stage();
    assert.throws(() => bank.publish(parents[0], parents[0]), /distinct/);
    f.probe("current", 7, 0, 0);
    assert.throws(() => bank.publish(...parents), /cutoff changed/);
  });

  for (const changesLabel of [false, true]) {
    test(`${changesLabel ? "scoring label" : "source evidence"} correction invalidates only future reads`, () => {
      const [capture, before, after] = changesLabel ? ["target-probe", "target-probe-label", "target-probe-label2"] : ["a00", "a00r2", "a00r3"];
      for (const captureBeforeCorrection of [true, false]) {
        const {f, bank, parents} = stage();
        bank.publish(...parents);
        const query = captureBeforeCorrection ? f.probe("current", 7, 0, 0) : f.Q("current");
        const previous = captureBeforeCorrection ? bank.read(query) : null;
        if (captureBeforeCorrection) assert(previous);
        f.ledger.correct("s", capture, before, after, 8, {status: "OK"}, "fixture correction");
        if (!captureBeforeCorrection) f.probe("current", 9, 0, 0);
        assert.deepEqual(bank.read(query), previous);
      }
    });
  }
  return {passed: tests.length, tests};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(run(), null, 2));
}

export {mergeOnce, revisionPublication};
