import assert from "node:assert/strict";

const outcomes = 5;
const cells = outcomes * outcomes;

function jointCell(bucket) {
  if (bucket.size !== 2) return null;
  const [a, b] = [...bucket.values()];
  if (a.scope.function === b.scope.function || a.value[0] < 0 || b.value[0] < 0) return null;
  const [left, right] = a.scope.function === "left" ? [a, b] : [b, a];
  return left.value[0] * outcomes + right.value[0];
}

export function pairMemory() {
  const groups = new Map();
  const counts = Array(cells).fill(0);

  return {
    // The caller supplies the previously active and newly accepted rows from the revision ledger.
    replace(before, after) {
      assert(before || after);
      if (after) {
        assert(after.kind === "observation" && ["left", "right"].includes(after.scope.function));
        assert(Number.isInteger(after.value[0]) && after.value[0] >= -1 && after.value[0] < outcomes);
      }
      const changed = [...new Set([before?.group, after?.group].filter(id => id !== undefined))];
      const pending = new Map(changed.map(id => [id, new Map(groups.get(id))]));
      if (before) {
        const old = pending.get(before.group);
        assert.equal(old.get(before.entity)?.revision, before.revision);
        old.delete(before.entity);
      }
      if (after) {
        const next = pending.get(after.group);
        assert(!next.has(after.entity));
        next.set(after.entity, after);
      }
      for (const [id, bucket] of pending) {
        const previous = jointCell(groups.get(id) ?? new Map());
        const next = jointCell(bucket);
        if (previous !== null) counts[previous]--;
        if (next !== null) counts[next]++;
        if (bucket.size) groups.set(id, bucket);
        else groups.delete(id);
      }
      assert(counts.every(x => Number.isSafeInteger(x) && x >= 0));
      return changed.length;
    },
    counts: () => counts.slice(),
    vector() {
      const total = counts.reduce((sum, x) => sum + x, 0);
      const denominator = total + 0.25;
      return [...counts.map(count => count / denominator), total / denominator, 0, 0, 0, 0, 0, 0];
    },
  };
}

export function conditional(memory, left) {
  assert(Number.isInteger(left) && left >= 0 && left < outcomes);
  const row = memory.slice(left * outcomes, (left + 1) * outcomes);
  const mass = row.reduce((sum, value) => sum + value, 0);
  return row.map(value => mass > 0 ? value / mass : 1 / outcomes);
}
