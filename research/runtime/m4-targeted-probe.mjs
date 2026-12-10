import assert from "node:assert/strict";
import {performance} from "node:perf_hooks";
import {laws, mass, observedClasses, probeBits, visibleLaw} from "../reference/m4-composition-laws.mjs";
import {budgetRows} from "../reference/math-parallel-pilot-v0.7.mjs";
import {replay} from "../reference/math-parallel-pilot-v0.8.mjs";

const held = [[1, 0, 0, 1, 0, 0, 0, 1, 1], [1, 1, 1, 0, 0, 0, 0, 1, 1]];
const original = [0, 3, 2, 0];
const wrong = [1, ...original.slice(1)];

function probeRows(sequence, firstRevision = 1) {
  return sequence.map((value, i) => {
    const capture = `probe-${i}`;
    const revision = `${capture}-${i === 0 ? firstRevision : 1}`;
    return {capture, revision, g: capture, cluster: capture, x: probeBits.map(bit => bit + 2),
      y: observedClasses[value], rho: 1, importance: 1};
  });
}

export function targetedProbe(support, learned, child, stage) {
  const deadline = performance.now() + 120_000;
  const histories = Array.from({length: 256}, (_, i) => Array.from({length: 4}, (_, j) => i >> (6 - 2 * j) & 3));
  const chronology = [...support, ...probeRows(original)];
  const prefix = chronology.map((_, i) => chronology.slice(0, i + 1));
  const changes = [probeRows(wrong, 2), probeRows(original, 3)];
  const path = [...prefix, ...changes.map(rows => [...support, ...rows])];
  const views = [...histories.map(sequence => probeRows(sequence)), ...changes]
    .map(rows => budgetRows([...support, ...rows]).rows);
  const cases = learned.map(({params, kind, seed, arm, memoryMask}) => ({params, kind, memoryMask,
    id: `${kind}-${seed}${arm ? `-${arm}` : ""}`,
    // Original slot membership uses descriptor, revision and mass. Probe labels do not change it.
    structures: kind === "B" ? replay(params, path).slice(-3).map(({slots}) => ({slots})) : undefined}));
  const descriptors = [probeBits, ...held];
  const outcomeLaws = descriptors.map(bits => laws(bits).map(row => row.map(value => value / mass)));
  const visible = laws(probeBits).map(visibleLaw);
  const correctionIndex = histories.findIndex(sequence => sequence.every((value, i) => value === original[i]));
  assert(correctionIndex >= 0);
  const report = child(stage, cases, {descriptors, histories, views, outcomeLaws, visible, correctionIndex}, deadline);
  assert(performance.now() <= deadline);
  return {sameSupport: support.length, probeCalls: original.length, probeBits, held, visible, outcomeLaws, ...report};
}
