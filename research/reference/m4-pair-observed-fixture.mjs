import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {observationLedger} from "./m4-pair-observation-ledger.mjs";

function revisions(caseData) {
  const {tool, prevalence, rule, pairs} = caseData;
  assert(pairs.length === 32 && [4, 8, 16, 24, 28].includes(prevalence) && [0, 1].includes(rule));
  const ledger = observationLedger(tool);
  const right = pairs.map((pair, index) => ledger.addPair(index, pair)[1]);
  const clean = ledger.read();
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
  selected.forEach((row, i) => ledger.correct(row, relinked[i]));
  const dirty = ledger.read();
  assert(dirty.direct.every((p, i) => Math.abs(p - expected[i] - Math.sign(0.5 - expected[i]) / half[i]) <= 1e-12));
  relinked.forEach((row, i) => ledger.correct(row, {...selected[i], revision: `${row.entity}/3`}));
  const restored = ledger.read();
  assert.deepEqual(restored, clean);
  return {tool, prevalence, rule, clean, dirty, restored};
}

const observed = JSON.parse(readFileSync(0, "utf8"));
assert(observed.length === 20);
process.stdout.write(JSON.stringify(observed.map(revisions)) + "\n");
