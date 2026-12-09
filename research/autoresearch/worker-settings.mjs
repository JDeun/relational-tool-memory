import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {recordingNoise as drift} from "./dependence-fixtures.mjs";
import {fit} from "./model.mjs";
import {word16Episode, word16Failure} from "./word-codec-fixtures.mjs";

const healthyOdds = (1 - drift) / drift;
const layouts = {
  shared: [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3],
  separate: Array.from({length: 11}, (_, i) => i),
};
const brier = (p, y) => 2 * (p - y) ** 2;
const summarize = rows => rows.reduce((power, {vote}) => power + (vote ? 1 : -1), 0);
const posterior = rows => 1 / (1 + healthyOdds ** -summarize(rows));

function perRevision(rows) {
  const revisions = new Map();
  for (const row of rows) {
    const earlier = revisions.get(row.revision);
    if (earlier) assert.equal(row.vote, earlier.vote, "setting model requires agreement");
    revisions.set(row.revision, row);
  }
  return [...revisions.values()];
}

function wordFixtures() {
  let readerCalls = 0;
  const read = (...args) => {
    readerCalls++;
    return word16Failure(...args);
  };
  const training = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3, read));
  const cases = Array.from({length: 16}, (_, i) => {
    const support = Array.from({length: 11}, (_, j) => {
      const x = j % 2 * 2;
      const name = `worker-${i}-job-${j}`;
      return {x, normal: read(name, x, i % 2), drifted: read(name, x ^ 2, i % 2)};
    });
    return {query: 3, support, outcome: read(`worker-${i}-target`, 3, i % 2)};
  });
  return {model: fit(training, 64), cases, readerCalls};
}

function measure(cases, revisions, groups) {
  const before = {perExecution: 0, perRevision: 0};
  const afterFaultRepair = {firstExecution: 0, withInvalidation: 0, perRevision: 0};
  let massBefore = 0, massAfter = 0;
  for (const {support, outcome} of cases) {
    for (let faults = 0; faults < 1 << groups; faults++) {
      let mass = 1;
      for (let group = 0; group < groups; group++) mass *= faults >> group & 1 ? drift : 1 - drift;
      const rows = support.map(({normal, drifted}, execution) => {
        const revision = revisions[execution];
        return {execution, revision, vote: faults >> revision & 1 ? drifted : normal};
      });
      const revisionRows = perRevision(rows);
      assert.equal(revisionRows.length, groups);
      const byExecution = posterior(rows);
      const byRevision = posterior(revisionRows);
      if (groups === rows.length) assert.equal(byExecution, byRevision);
      before.perExecution += mass * brier(byExecution, outcome);
      before.perRevision += mass * brier(byRevision, outcome);
      massBefore += mass;

      if (!(faults & 1)) continue;
      const repaired = {execution: 0, revision: groups, vote: support[0].normal};
      const executionUpdate = [repaired, ...rows.slice(1)];
      const invalidated = executionUpdate.filter(row => row.revision !== 0);
      const repairedByRevision = posterior(perRevision(invalidated));
      assert.equal(posterior(invalidated), repairedByRevision);
      afterFaultRepair.firstExecution += mass * brier(posterior(executionUpdate), outcome);
      afterFaultRepair.withInvalidation += mass * brier(posterior(invalidated), outcome);
      afterFaultRepair.perRevision += mass * brier(repairedByRevision, outcome);
      massAfter += mass;
    }
  }
  assert(Math.abs(massBefore - cases.length) < 1e-8);
  assert(Math.abs(massAfter - cases.length * drift) < 1e-8);
  const mean = (scores, mass) => Object.fromEntries(
    Object.entries(scores).map(([policy, total]) => [policy, total / mass]),
  );
  return {settings: groups, assignments: 1 << groups, before: mean(before, massBefore),
    afterFaultRepair: mean(afterFaultRepair, massAfter)};
}

function evaluate(family, {model, cases, readerCalls}) {
  assert.equal(readerCalls, 512);
  assert.equal(cases.length, 16);
  assert.equal(cases.reduce((sum, row) => sum + row.outcome, 0), cases.length / 2);
  const normalized = cases.map(({query, support, outcome}) => {
    const orientation = model.vote({x: query, y: 0});
    const aligned = support.map(({x, normal, drifted}) => ({
      normal: model.vote({x, y: normal}) ^ orientation,
      drifted: model.vote({x, y: drifted}) ^ orientation,
    }));
    assert(aligned.every(row => row.normal === outcome && row.drifted !== outcome));
    return {support: aligned, outcome};
  });
  const shared = measure(normalized, layouts.shared, 4);
  const separate = measure(normalized, layouts.separate, 11);
  const keep = shared.before.perExecution - shared.before.perRevision >= 0.01 &&
    separate.before.perExecution === separate.before.perRevision &&
    shared.afterFaultRepair.firstExecution - shared.afterFaultRepair.perRevision >= 0.01 &&
    shared.afterFaultRepair.withInvalidation === shared.afterFaultRepair.perRevision;
  return {family, mask: model.selected, cases: cases.length, readerCalls, shared, separate, keep};
}

const csv = csvFixtures(["worker-settings"]);
const families = [evaluate("word", wordFixtures()),
  evaluate("plain_csv", {...csv, model: scopedCsv(csv.training).regular})];
console.log(JSON.stringify({run: "061", settingDrift: drift, layouts, families}, null, 2));
