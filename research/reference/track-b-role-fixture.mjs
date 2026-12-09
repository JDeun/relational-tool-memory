import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {initialize} from "./freeze-budget-v1.mjs";
import {C, shapes} from "./math-backward-v0.2.mjs";
import {budgetRows} from "./math-parallel-pilot-v0.7.mjs";
import {replay} from "./math-parallel-pilot-v0.8.mjs";

const source = fileURLToPath(new URL("./two-mode-memory-pilot.mjs", import.meta.url));
const {trainingDigest, counts, histories, distributions} = JSON.parse(execFileSync(process.execPath, [source, "--fixture"], {encoding: "utf8"}));

function snapshot(params, history) {
  const rows = budgetRows(history.at(-1)).rows;
  const active = new Set(rows.map(row => row.revision));
  const projected = history.map(view => view.filter(row => active.has(row.revision)));
  const {slots} = replay(params, projected).at(-1);
  assert.deepEqual(slots.flatMap(slot => slot.members).sort(), [...active].sort());
  return {rows, slots};
}

const cases = [11, 23, 47].map(seed => {
  const params = initialize(seed, "B");
  const banks = histories.map(rows => {
    const prefix = rows.map((_, i) => rows.slice(0, i + 1));
    const [first, ...rest] = rows;
    const dirty = [{...first, revision: `${first.capture}-2`, y: 4 - first.y}, ...rest];
    const restored = [{...first, revision: `${first.capture}-3`}, ...rest];
    const repeated = [...rows, ...rows.map(row => ({...row, capture: `${row.capture}-retry`, revision: `${row.revision}-retry`}))];
    const clean = snapshot(params, prefix);
    const published = JSON.stringify(clean);
    const corrected = snapshot(params, [...prefix, dirty, restored]);
    const wrong = snapshot(params, [...prefix, dirty]);
    const retried = snapshot(params, [...prefix, repeated]);
    assert.equal(JSON.stringify(clean), published);
    assert(!wrong.rows.some(row => row.revision === first.revision));
    assert(corrected.rows.some(row => row.revision === restored[0].revision));
    assert(!corrected.rows.some(row => row.revision === first.revision || row.revision === dirty[0].revision));
    assert.equal(retried.rows.reduce((total, row) => total + row.w, 0), 4);
    return {clean, dirty: wrong, restored: corrected, retry: retried};
  });
  return {seed, params, banks};
});

console.log(JSON.stringify({trainingDigest, counts, distributions, constants: C, shapes, cases}));
