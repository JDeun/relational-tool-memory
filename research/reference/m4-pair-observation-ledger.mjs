import assert from "node:assert/strict";
import {replay} from "./evidence-contract-v0.2.mjs";
import {conditional, pairMemory} from "./m4-joint-pair-state.mjs";

export function observationLedger(tool) {
  assert(["compression", "csv"].includes(tool));
  const state = pairMemory(), events = [];
  let active = replay([], 0);

  function apply(op, record, target) {
    const seq = events.length + 1;
    const before = target && active.archive.get(target);
    events.push({id: `${tool}-${seq}`, seq, at: seq, op, record, target, reason: target && "pair evidence revision"});
    active = replay(events, seq);
    assert(state.replace(before, record) <= 2);
  }

  return {
    addPair(index, pair) {
      assert(pair.length === 2 && pair.every(y => y === 0 || y === 1));
      const group = `p${index}`;
      return ["left", "right"].map((role, i) => {
        const entity = `${role}-${group}`;
        const row = {kind: "observation", entity, revision: `${entity}/1`, group, value: [pair[i]], assignment: [1],
          observedAt: 0, validFrom: 0, validTo: null,
          scope: {tool, version: "1", environment: "public", function: role}};
        apply("ADD", row);
        return row;
      });
    },
    correct(prior, next) {
      apply("CORRECT", next, prior.revision);
    },
    read() {
      const vector = state.vector();
      return {vector, direct: [0, 1].map(cue => conditional(vector, cue)[1])};
    },
  };
}
