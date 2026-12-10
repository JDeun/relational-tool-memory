import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {observationLedger} from "./m4-pair-observation-ledger.mjs";

function revisions({tool, rare, n, truth, count, pairs, reread}) {
  assert([0, 1].includes(rare) && [4, 8].includes(n) && [1, 3].includes(truth));
  assert(pairs.length === 32 && Number.isInteger(count) && count >= 0 && count <= n);
  assert(pairs.filter(([left]) => left === rare).length === n);
  const ledger = observationLedger(tool);
  const right = pairs.map((pair, index) => ledger.addPair(index, pair)[1]);
  const clean = ledger.read();
  assert(Math.abs(clean.direct[rare] - count / n) <= 1e-12);
  assert(Math.abs(clean.direct[1 - rare] - (1 - truth / 4)) <= 1e-12);

  const target = right[pairs.findIndex(([left]) => left === rare)];
  assert(reread === target.value[0]);
  const wrong = {...target, value: [1 - reread], revision: `${target.entity}/2`};
  ledger.correct(target, wrong);
  const dirty = ledger.read();
  const dirtyCount = count + 1 - 2 * reread;
  assert(Math.abs(dirty.direct[rare] - dirtyCount / n) <= 1e-12);
  ledger.correct(wrong, {...target, value: [reread], revision: `${target.entity}/3`});
  const restored = ledger.read();
  assert.deepEqual(restored, clean);
  return {tool, rare, n, truth, count, dirtyCount, clean, dirty, restored};
}

const observed = JSON.parse(readFileSync(0, "utf8"));
assert(observed.length === 112);
process.stdout.write(JSON.stringify(observed.map(revisions)) + "\n");
