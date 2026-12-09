import assert from "node:assert/strict";
import {generateKeyPairSync} from "node:crypto";
import {boundRead, issueCapturedReadReceipt, issueReadReceipt, verifiedPairXor} from "./read-receipt.mjs";
import {digest} from "./word-codec-fixtures.mjs";
import {workerFixtures} from "./worker-fixtures.mjs";

const trust = generateKeyPairSync("ed25519");
const settingRate = 1 / 8;
const localRate = 3 / 8;
const residualBound = 1 / 8;
const recordsPerInput = 6;
const testsPerInput = 4;

function sample(family, fixture, i, draw, residual, misplaced = false, condition) {
  const batch = `${condition ? "080" : "078"}-${family}-${i}-${draw}-${residual}`;
  const flip = (name, step, rate) =>
    Number(digest([batch, name, step]).readUInt32BE() / 2 ** 32 < rate);
  const job = (trace, role, id) => ({...trace, role, id, batch, contract: `${family}/read/v1`});
  const read = (request, override) => Boolean(override ? request.drifted : request.normal);
  const settings = j => flip("setting", j, condition?.settingRate ?? settingRate) ^
    flip("local", j, condition?.localRate ?? localRate);
  const raw = [];
  for (const [j, trace] of fixture.trace.probes.entries()) {
    const shared = settings(j);
    const state = {worker: `worker-${j}-incarnation-1`, revision: "settings-1", capture: `${batch}-capture-${j}`};
    const support = job(fixture.trace.supports[j], "support", `support-${j}`);
    const probe = job(trace, "probe", `probe-${j}`);
    const supportFailed = read(support, shared ^ flip("residual-support", j, residual));
    const probeFailed = read(probe, shared ^ flip("residual-probe", j, residual));
    const probeState = misplaced && j === 0 ? {...state, capture: `${state.capture}-different`} : state;
    const receipts = [issueCapturedReadReceipt(support, state, supportFailed, trust.privateKey),
      issueCapturedReadReceipt(probe, probeState, probeFailed, trust.privateKey)];
    const corrected = verifiedPairXor({...state, supports: [support], probe}, receipts, trust.publicKey);
    if (corrected === null) return null;
    const vote = Number(supportFailed) ^ support.normalization;
    assert.equal(corrected, vote ^ Number(probeFailed));
    raw.push(vote, Number(probeFailed));
  }
  const j = fixture.trace.probes.length;
  const last = job(fixture.trace.supports[j], "support", "unpaired");
  const state = {worker: `worker-${j}-incarnation-1`, revision: "settings-1"};
  const receipt = issueReadReceipt(last, state, read(last, settings(j) ^ flip("residual", j, residual)), trust.privateKey);
  const observed = boundRead(last, receipt, trust.publicKey);
  assert(observed?.worker === state.worker && observed.revision === state.revision);
  raw.push(Number(observed.failed) ^ last.normalization);
  return {id: batch, bits: raw, target: fixture.outcome};
}

const mode = process.argv[2];
assert(process.argv.length <= 3 && [undefined, "--calibration", "--new-csv"].includes(mode));
const newCsv = mode === "--new-csv";
const calibrate = mode === "--calibration";
const [word, csv] = workerFixtures("worker-probes", newCsv);
assert.equal(word.family, "word");
assert.equal(csv.family, "plain_csv");
const collect = ({family, cases}, repeats, residual, schedule = "", condition) => Array.from({length: repeats}, (_, draw) =>
  cases.map((row, i) => sample(family, row, i, schedule ? `${schedule}-${draw}` : draw, residual, false, condition))).flat();
const train = collect(word, recordsPerInput, 1 / 16);
const conditions = [{settingRate, localRate, residual: 1 / 16}, {settingRate, localRate, residual: residualBound},
  {settingRate: 3 / 8, localRate: 1 / 4, residual: residualBound}];
const holdout = newCsv ? conditions.map((condition, i) => ({...condition,
  rows: collect(csv, testsPerInput, condition.residual, `eval-${i}`, condition)})) : [1 / 16, residualBound].map(residual =>
  ({residual, rows: collect(csv, testsPerInput, residual, calibrate ? "eval-079" : "")}));
const rejected = csv.cases.map((row, i) => sample(csv.family, row, i, "misplaced", residualBound, true));
assert.equal(rejected.length, newCsv ? 32 : 16);
assert(rejected.every(row => row === null));
assert.equal(train.length, 96);
for (const {rows} of holdout) assert.equal(rows.length, newCsv ? 128 : 64);
for (const rows of [train, ...holdout.map(entry => entry.rows)]) {
  assert(rows.every(row => row.bits.length === 11));
  assert.equal(new Set(rows.map(row => row.id)).size, rows.length);
  assert.equal(rows.reduce((count, row) => count + row.target, 0), rows.length / 2);
}
const report = {run: newCsv ? "080" : calibrate ? "079" : "078", settingRate, localRate, residualBound, outsideCaptureRejected: rejected.length,
  physicalReaderCalls: {word: word.readerCalls, plain_csv: csv.readerCalls}, train, holdout};
if (calibrate || newCsv) {
  report.calibration = collect(word, testsPerInput, 1 / 16, "cal-079");
  const ids = [...train, ...report.calibration, ...holdout.flatMap(row => row.rows)].map(row => row.id);
  assert.equal(report.calibration.length, 64);
  assert.equal(report.calibration.reduce((count, row) => count + row.target, 0), 32);
  assert.equal(new Set(ids).size, ids.length);
}
console.log(JSON.stringify(report));
