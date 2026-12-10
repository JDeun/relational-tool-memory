import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {replay} from "./evidence-contract-v0.2.mjs";
import {conditional, pairMemory} from "./m4-joint-pair-state.mjs";

function revisions(caseData) {
  const {tool, prevalence, rule, pairs} = caseData;
  assert(["compression", "csv"].includes(tool));
  assert(pairs.length === 32 && [4, 8, 16, 24, 28].includes(prevalence) && [0, 1].includes(rule));
  const state = pairMemory(), events = [];
  let active = replay([], 0);

  function apply(op, record, target) {
    const seq = events.length + 1;
    const before = target && active.archive.get(target);
    events.push({id: `${tool}-${seq}`, seq, at: seq, op, record, target, reason: target && "pair link revision"});
    active = replay(events, seq);
    assert(state.replace(before, record) <= 2);
  }

  const right = [];
  for (const [index, pair] of pairs.entries()) {
    assert(pair.length === 2 && pair.every(y => y === 0 || y === 1));
    const group = `p${index}`;
    for (const [i, role] of ["left", "right"].entries()) {
      const entity = `${role}-${group}`;
      const row = {kind: "observation", entity, revision: `${entity}/1`, group, value: [pair[i]], assignment: [1],
        observedAt: 0, validFrom: 0, validTo: null,
        scope: {tool, version: "1", environment: "public", function: role}};
      apply("ADD", row);
      if (role === "right") right.push(row);
    }
  }

  const current = () => {
    const vector = state.vector();
    return {vector, direct: [0, 1].map(cue => conditional(vector, cue)[1])};
  };
  const clean = current();
  const half = [prevalence, 32 - prevalence];
  assert(half.every((n, cue) => pairs.filter(([left]) => left === cue).length === n));
  const expected = rule === 0 ? [1 / 4, 3 / 4] : [3 / 4, 1 / 4];
  assert(clean.direct.every((p, i) => Math.abs(p - expected[i]) <= 1e-12));
  const selected = [0, 1].map(cue => {
    const index = pairs.findIndex(([left, outcome]) => left === cue && outcome === Number(expected[cue] > 0.5));
    assert(index >= 0);
    return right[index];
  });
  const relinked = selected.map((row, i) => ({...row, group: selected[1 - i].group, revision: `${row.entity}/2`}));
  selected.forEach((row, i) => apply("CORRECT", relinked[i], row.revision));
  const dirty = current();
  assert(dirty.direct.every((p, i) => Math.abs(p - expected[i] - Math.sign(0.5 - expected[i]) / half[i]) <= 1e-12));
  relinked.forEach((row, i) => apply("CORRECT", {...selected[i], revision: `${row.entity}/3`}, row.revision));
  const restored = current();
  assert.deepEqual(restored, clean);
  return {tool, prevalence, rule, clean, dirty, restored};
}

const observed = JSON.parse(readFileSync(0, "utf8"));
assert(observed.length === 20);
process.stdout.write(JSON.stringify(observed.map(revisions)) + "\n");
