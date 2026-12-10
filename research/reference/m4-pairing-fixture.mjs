export const marginal = [0, 0, 1, 1];
export const identity = [0, 1, 2, 3], cross = [2, 3, 0, 1];

function permutations(xs) {
  return xs.length === 0 ? [[]] : xs.flatMap((x, i) => permutations(xs.filter((_, j) => i !== j))
    .map(remaining => [x, ...remaining]));
}

export const pairings = permutations(identity);

export function snapshot(pairing, version = 1) {
  return [0, 1].flatMap(role => marginal.map((y, i) => {
    const capture = `stage-${role}-${i}`;
    const g = `pair-${role === 0 ? i : pairing.indexOf(i)}`;
    return {capture, revision: `${capture}-${role === 0 ? 1 : version}`, g, cluster: g, rho: 1, importance: 1,
      x: [role + 2, 2, 2, 2, 2, 2, 2, 2, 2], y};
  }));
}
