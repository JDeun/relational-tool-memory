// M3 bounded, in-process revision trial on a common authenticated cohort.
// Saved probe inputs are counterfactual diagnostics on corrected evidence;
// this object does not rewrite their original historical ledger views.
import {createHash} from "node:crypto";
import * as E from "./evidence-contract-v0.2.mjs";
import * as O from "./outcome-transfer-v0.1.mjs";
import * as M from "./math-backward-v0.2.mjs";
import * as A from "./math-admission-v0.2.mjs";
import * as B from "./math-parallel-pilot-v0.6.mjs";
import * as W from "./math-parallel-pilot-v0.7.mjs";
import * as D from "./math-parallel-pilot-v0.8.mjs";
import * as L from "./math-parallel-pilot-v0.10.mjs";
import {memoryCertificate} from "./math-memory-sensitivity-v0.11.mjs";

function check(condition, message) {
  if (!condition) throw Error(message);
}

function copy(value) {
  return JSON.parse(E.canonical(value));
}

function same(left, right) {
  return E.canonical(left) === E.canonical(right);
}

function digest(value) {
  return createHash("sha256").update(E.canonical(value)).digest("hex");
}

function referenceKey(ref) {
  check(ref && typeof ref === "object" && !Array.isArray(ref)
    && Object.keys(ref).length === 2
    && [ref.namespace, ref.id].every(value => typeof value === "string"
      && value.length > 0 && value.trim() === value && value !== "unknown"), "reference");
  return E.canonical([ref.namespace, ref.id]);
}

function policyConfig(config) {
  check(config && typeof config === "object" && !Array.isArray(config)
    && Object.keys(config).every(key => ["lambda", "retain", "minGain"].includes(key)), "configuration schema");
  const value = {lambda: .001, retain: .01, minGain: .0001, ...config};
  check(Number.isFinite(value.lambda) && value.lambda >= 0 && Number.isFinite(value.lambda * M.C.P)
    && Number.isFinite(value.retain) && value.retain >= 0 && value.retain <= 1
    && Number.isFinite(value.minGain) && value.minGain > 0, "configuration domain");
  return value;
}

/** Validate identities as well as the dynamic writer's exact coverage rule. */
function validateStructure(params, rows, structure) {
  check(structure && typeof structure === "object" && !Array.isArray(structure)
    && Number.isSafeInteger(structure.next) && structure.next >= 1
    && Array.isArray(structure.slots) && structure.slots.length <= M.C.P, "structure");
  const slotIDs = new Set(), memberIDs = new Set();
  const slots = structure.slots.map(slot => {
    check(slot && typeof slot === "object" && Number.isSafeInteger(slot.id)
      && slot.id > 0 && slot.id < structure.next && !slotIDs.has(slot.id)
      && Array.isArray(slot.members) && slot.members.length > 0, "slot identity");
    slotIDs.add(slot.id);
    const members = slot.members.map(id => {
      check(typeof id === "string" && id.length > 0 && !memberIDs.has(id), "member identity");
      memberIDs.add(id);
      return id;
    });
    return {id: slot.id, members};
  });
  const eligible = D.observations(params, rows).z.map(row => row.id).sort();
  check(same([...memberIDs].sort(), eligible), "complete eligible structure coverage");
  return {next: structure.next, slots};
}

function publicationSnapshot(publication) {
  return copy({
    cutoff: publication.cutoff,
    rows: publication.rows,
    state: publication.state,
    schedule: publication.schedule,
    reused: publication.reused,
    recomputed: publication.recomputed,
    dependencies: publication.dependencies,
    vocab: publication.vocab,
    policyIdentity: digest(publication.policy),
    parameterIdentity: digest(publication.parameters),
  });
}

/**
 * A two-publication, single-proposal diagnostic protocol.
 *
 * Private copies and phases prevent mutation/retrospective label changes within
 * this object. They do not prove that a caller did not inspect other candidates
 * elsewhere, establish source truth, or provide population/model-selection
 * guarantees. Preservation roles are obligations, not claims of independence.
 */
class NeuralRevisionTrial {
  #ledger; #policy; #vocabRef; #descriptorRef; #params; #probes;
  #mode; #config; #bank; #initial; #repaired = null;
  #proposal = null; #decision = null; #phase = "initial"; #bindingIdentity;

  constructor({ledger, policy, vocabRef, descriptorRef, params, probes,
    mode = "revise", config = {}}) {
    check(ledger instanceof A.MathLedger && policy instanceof W.FrozenEvidencePolicy
      && policy.boundTo(ledger, vocabRef), "bound ledger/policy");
    referenceKey(vocabRef); referenceKey(descriptorRef);
    M.validateParams(params);
    check(["compress", "form", "revise"].includes(mode), "trial mode");
    check(Array.isArray(probes) && probes.length > 0 && probes.length <= M.C.cap, "probe cap");
    this.#ledger = ledger;
    this.#policy = policy;
    this.#vocabRef = copy(vocabRef);
    this.#descriptorRef = copy(descriptorRef);
    this.#params = Array.from(params);
    this.#mode = mode;
    this.#config = policyConfig(config);
    const snapshot = ledger.snapshot(), rows = this.#cohort(snapshot.seq);
    const ids = new Set();
    this.#probes = probes.map(declaration => {
      check(declaration && typeof declaration === "object"
        && Object.keys(declaration).length === 3
        && ["ref", "role", "w"].every(key => Object.hasOwn(declaration, key)), "probe schema");
      const id = referenceKey(declaration.ref);
      check(!ids.has(id) && ["target", "protected"].includes(declaration.role)
        && Number.isFinite(declaration.w) && declaration.w > 0 && declaration.w <= 1, "probe declaration");
      ids.add(id);
      const capture = snapshot.active.find(row => row.registryKind === "capture" && row.revision === id);
      check(capture && capture.data.split === "validation" && !capture.data.fit
        && capture.data.decision !== null, "validation decision probe required");
      check(!snapshot.archive.some(row => row.kind === "observation" && row.captureRevision === id), "probe already observed");
      const view = policy.view(declaration.ref);
      check(view.query.y === null && same(view.rows, rows), "complete common probe cohort");
      return copy({
        id, ref: declaration.ref, role: declaration.role, w: declaration.w,
        query: view.query, originalCaptureCutoff: view.cutoff,
        originalViewIdentity: view.viewIdentity,
      });
    });
    const totalWeight = this.#probes.reduce((total, probe) => total + probe.w, 0);
    check(Number.isFinite(totalWeight) && totalWeight > 0, "probe weight mass");
    this.#bindingIdentity = digest({
      protocol: "neural-revision-trial-v0.11", cutoff: snapshot.seq,
      vocabRef: this.#vocabRef, descriptorRef: this.#descriptorRef,
      policy: policy.identity, params: this.#params, probes: this.#probes,
      mode: this.#mode, config: this.#config,
    });
    this.#bank = new D.DynamicBank(ledger, policy, this.#vocabRef, this.#descriptorRef, this.#params);
    const publication = this.#bank.publish();
    check(publication.cutoff === snapshot.seq && same(publication.rows, rows), "initial publication binding");
    validateStructure(this.#params, rows, publication.state);
    this.#initial = publicationSnapshot(publication);
  }

  #cohort(cutoff) {
    const cohort = B.cohort(this.#ledger, cutoff, this.#vocabRef, this.#descriptorRef);
    return this.#policy.prepare(cutoff, cohort.rows).rows;
  }

  #requireUnobserved(snapshot) {
    const ids = new Set(this.#probes.map(probe => probe.id));
    check(!snapshot.archive.some(row => row.kind === "observation" && ids.has(row.captureRevision)), "probe label before proposal");
  }

  get phase() { return this.#phase; }
  get bindingIdentity() { return this.#bindingIdentity; }
  get initial() { return copy(this.#initial); }
  get repaired() { return copy(this.#repaired); }
  get proposal() { return copy(this.#proposal); }
  get decision() { return copy(this.#decision); }
  get declarations() { return copy(this.#probes); }

  repair() {
    check(this.#phase === "initial", "repair phase");
    const snapshot = this.#ledger.snapshot();
    check(snapshot.seq > this.#initial.cutoff, "repair requires advanced ledger");
    this.#requireUnobserved(snapshot);
    const rows = this.#cohort(snapshot.seq);
    const originals = new Map(this.#initial.rows.map(row => [row.capture, row]));
    for (const row of rows) {
      const original = originals.get(row.capture);
      check(original, "revision trial forbids added captures");
      check(["x", "g", "cluster", "rho", "importance"].every(field => same(row[field], original[field])), "revision trial changed fixed contributor metadata");
    }
    // Evidence correction is already committed in the ledger. This publication
    // is unconditional and becomes the valid baseline even if a proposal fails.
    const publication = this.#bank.publish();
    check(publication.cutoff === snapshot.seq && same(publication.rows, rows)
      && publication.schedule.length === 2, "two-publication repair binding");
    validateStructure(this.#params, rows, publication.state);
    this.#repaired = publicationSnapshot(publication);
    this.#phase = "repaired";
    return this.repaired;
  }

  propose(structure) {
    check(this.#phase === "repaired" && this.#ledger.size === this.#repaired.cutoff, "single proposal at repair cutoff");
    this.#requireUnobserved(this.#ledger.snapshot());
    const rows = this.#repaired.rows;
    const baseline = validateStructure(this.#params, rows, this.#repaired.state);
    const candidate = validateStructure(this.#params, rows, structure);
    const predictions = this.#probes.map(probe => {
      const before = D.relationGraph(this.#params, probe.query, rows, baseline, false);
      const after = D.relationGraph(this.#params, probe.query, rows, candidate, false);
      const certificate = memoryCertificate(this.#params, probe.query, before, after);
      return {id: probe.id, role: probe.role, w: probe.w,
        query: probe.query, before, after, old: before.p, new: after.p, certificate};
    });
    this.#proposal = copy({
      cutoff: this.#repaired.cutoff,
      baseline, candidate,
      oldCount: baseline.slots.length, newCount: candidate.slots.length,
      predictions,
      identity: digest({binding: this.#bindingIdentity, rows, baseline, candidate, predictions}),
    });
    this.#phase = "proposed";
    return this.proposal;
  }

  evaluate() {
    if (this.#decision) return this.decision;
    check(this.#phase === "proposed", "evaluation phase");
    const now = this.#ledger.snapshot();
    const first = this.#probes.map(probe => {
      const observations = now.archive.filter(row => row.kind === "observation" && row.captureRevision === probe.id)
        .sort((left, right) => left.availableSeq - right.availableSeq);
      check(observations.length > 0 && observations[0].availableSeq > this.#proposal.cutoff, "post-proposal first observation required");
      return observations[0];
    });
    const labelCutoff = Math.max(...first.map(row => row.availableSeq));
    const snapshot = this.#ledger.snapshot(labelCutoff);
    for (const observation of first) {
      check(snapshot.active.some(row => row.kind === "observation"
        && row.captureRevision === observation.captureRevision && row.revision === observation.revision), "first label corrected or retracted before complete cutoff");
    }
    check(same(this.#cohort(labelCutoff), this.#repaired.rows), "evidence changed before label cutoff");
    const scoredRows = this.#proposal.predictions.map((prediction, index) => {
      const observation = first[index];
      const y = observation.status === null ? null : O.LABELS.indexOf(O.STATUS[observation.status]);
      check(y === null || Number.isInteger(y) && y >= 0 && y < M.C.Y, "scoring outcome");
      return {id: prediction.id, scope: prediction.role === "target" ? "affected" : "protected",
        w: prediction.w, y, old: prediction.old, new: prediction.new};
    });
    const score = L.decide(scoredRows, this.#mode,
      this.#proposal.oldCount, this.#proposal.newCount, this.#config);
    check([score.lower, score.upper, score.gain].every(value => value === null || Number.isFinite(value))
      && [score.known, score.drift, score.protectedCount].every(Number.isFinite), "nonfinite decision score");
    const protectedPredictions = this.#proposal.predictions.filter(prediction => this.#mode === "compress" || prediction.role === "protected");
    const maximumProtectedEndpointBound = protectedPredictions.length
      ? Math.max(...protectedPredictions.map(prediction => prediction.certificate.endpointTVBound)) : null;
    const certificateAccepted = maximumProtectedEndpointBound !== null
      && maximumProtectedEndpointBound <= this.#config.retain;
    const accepted = score.accepted && certificateAccepted;
    this.#decision = copy({
      bindingIdentity: this.#bindingIdentity,
      proposalIdentity: this.#proposal.identity,
      mode: this.#mode, config: this.#config,
      repairCutoff: this.#repaired.cutoff, proposalCutoff: this.#proposal.cutoff, labelCutoff,
      labels: first.map(observation => ({capture: observation.captureRevision,
        revision: observation.revision, availableSeq: observation.availableSeq, status: observation.status})),
      labelRevisions: first.map(observation => observation.revision),
      rows: this.#repaired.rows, correctedRows: this.#repaired.rows,
      oldCount: this.#proposal.oldCount, newCount: this.#proposal.newCount,
      predictions: this.#proposal.predictions, scoreRows: scoredRows, score,
      baselineStructure: this.#proposal.baseline, candidateStructure: this.#proposal.candidate,
      maximumProtectedEndpointBound, protectedBound: maximumProtectedEndpointBound, certificateAccepted, accepted,
      selectedStructure: accepted ? this.#proposal.candidate : this.#proposal.baseline,
      selection: accepted ? "candidate" : "corrected_baseline",
      scope: "One fixed in-process counterfactual diagnostic proposal on corrected common evidence; binary64 finite-probe checks, no historical-view rewrite or population retention claim.",
    });
    this.#phase = "evaluated";
    return this.decision;
  }
}

export {NeuralRevisionTrial, validateStructure};
