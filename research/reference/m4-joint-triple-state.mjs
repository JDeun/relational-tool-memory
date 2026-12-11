import assert from "node:assert/strict";

export const roles = ["a", "b", "c"];
const outcomes = 5;

function cell(bucket) {
  if (bucket.size !== roles.length) return null;
  const assigned = new Map([...bucket.values()].map(row => [row.scope.function, row.value[0]]));
  if (assigned.size !== roles.length || [...assigned.values()].some(value => value < 0)) return null;
  const [a, b, c] = roles.map(role => assigned.get(role));
  return (a * outcomes + b) * outcomes + c;
}

export function tripleMemory(scope) {
  const groups = new Map();
  const counts = Array(outcomes ** roles.length).fill(0);
  const dimensions = ["tool", "version", "environment"];

  return {
    replace(before, after) {
      assert(before || after);
      for (const row of [before, after].filter(Boolean)) {
        assert(row.kind === "observation" && roles.includes(row.scope.function));
        assert(dimensions.every(key => row.scope[key] === scope[key]));
        assert(row.value.length === 1 && Number.isInteger(row.value[0])
          && row.value[0] >= -1 && row.value[0] < outcomes);
      }
      const changed = new Set([before, after].filter(Boolean).map(row => row.group));
      const pending = new Map([...changed].map(id => [id, new Map(groups.get(id))]));
      if (before) {
        const group = pending.get(before.group);
        assert.equal(group.get(before.entity)?.revision, before.revision);
        group.delete(before.entity);
      }
      if (after) {
        const group = pending.get(after.group);
        assert(!group.has(after.entity));
        group.set(after.entity, after);
      }
      for (const [id, group] of pending) {
        const previous = groups.has(id) ? cell(groups.get(id)) : null;
        const next = cell(group);
        if (previous !== null) counts[previous]--;
        if (next !== null) counts[next]++;
        if (group.size) groups.set(id, group);
        else groups.delete(id);
      }
      assert(counts.every(value => Number.isSafeInteger(value) && value >= 0));
      return changed.size;
    },
    counts: () => counts.slice(),
    row(a, b) {
      assert([a, b].every(value => Number.isInteger(value) && value >= 0 && value < outcomes));
      const start = (a * outcomes + b) * outcomes;
      const row = counts.slice(start, start + outcomes);
      const mass = row.reduce((sum, value) => sum + value, 0);
      const denominator = mass + 0.25;
      return [...row.map(value => value / denominator), mass / denominator, ...Array(26).fill(0)];
    },
  };
}

export function conditional(row) {
  assert(row.length === 32);
  return row.slice(0, outcomes).map(value => row[5] > 0 ? value / row[5] : 1 / outcomes);
}
